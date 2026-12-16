"""Evaluation, text generation, and Hugging Face Llama export for Optimus.

Capabilities:
1. Load a saved checkpoint (automatically stripping torch.compile '_orig_mod.'
   and DDP 'module.' key prefixes).
2. Restore the exact OptimusConfig and verify weight tying.
3. Evaluate deterministic validation cross-entropy loss and perplexity.
4. Generate samples across 10 predefined prompts using temperature, top-k,
   and top-p sampling, saving them to outputs/samples.txt.
5. Export weights, config, and GPT-2 tokenizer in Hugging Face format
   (LlamaConfig + LlamaForCausalLM) and verify round-trip reload and
   forward-pass logit equivalence against OptimusModel.

Usage:
    python eval.py --checkpoint checkpoints/best.pt --data-dir data --output-dir outputs
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from config import OptimusConfig
from model import OptimusModel, detect_sdpa_backend, strip_compiled_prefix
from prepare_data import GPT2TokenizerAdapter, ShardedTokenDataset
from train import evaluate_loss, find_latest_checkpoint


DEFAULT_PROMPTS: List[str] = [
    "Explain how photosynthesis converts sunlight into chemical energy in plants:",
    "In computer science, a hash table achieves average O(1) lookup time because",
    "The laws of thermodynamics govern energy conservation and entropy. Specifically,",
    "Write a short overview of why the Roman Republic transitioned into the Roman Empire:",
    "To solve a system of linear equations using Gaussian elimination, first",
    "Deep learning models trained with stochastic gradient descent generalize well when",
    "In a distant observatory perched above the Atacama Desert, the astronomer noticed",
    "Compare renewable energy sources such as solar photovoltaics and offshore wind:",
    "Python generators are memory-efficient iterators that yield values lazily. For example,",
    "The human immune system distinguishes between self and foreign pathogens through",
]


def load_optimus_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> Tuple[OptimusModel, OptimusConfig, Dict[str, Any]]:
    """Load OptimusModel and config from checkpoint, stripping compiled prefixes."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # weights_only=False required for PyTorch 2.6+ because checkpoints store
    # optimizer/scheduler/RNG/config dicts alongside tensor weights.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_config" not in ckpt:
        raise KeyError(f"Checkpoint {ckpt_path} is missing 'model_config'.")

    model_cfg = OptimusConfig.from_dict(ckpt["model_config"])
    model = OptimusModel(model_cfg)

    raw_sd = ckpt.get("model_state_dict", ckpt.get("model"))
    if raw_sd is None:
        raise KeyError(f"Checkpoint {ckpt_path} is missing 'model_state_dict'.")

    cleaned_sd = strip_compiled_prefix(raw_sd)
    model.load_state_dict(cleaned_sd, strict=True)
    model.tie_weights()
    model.assert_weights_tied()
    model.to(device)
    model.eval()
    return model, model_cfg, ckpt


def optimus_to_hf_state_dict(
    optimus_model: OptimusModel,
    target_dtype: Optional[torch.dtype] = None,
) -> Dict[str, torch.Tensor]:
    """Map Optimus state_dict keys 1-to-1 to Hugging Face LlamaForCausalLM."""
    src = strip_compiled_prefix(optimus_model.state_dict())
    cfg = optimus_model.config
    dst: Dict[str, torch.Tensor] = {}

    def _cast(t: torch.Tensor) -> torch.Tensor:
        t_cpu = t.detach().cpu().clone()
        return t_cpu.to(target_dtype) if target_dtype is not None else t_cpu

    dst["model.embed_tokens.weight"] = _cast(src["tok_embeddings.weight"])
    dst["model.norm.weight"] = _cast(src["norm.weight"])
    if "lm_head.weight" in src:
        dst["lm_head.weight"] = _cast(src["lm_head.weight"])
    elif cfg.tie_word_embeddings:
        dst["lm_head.weight"] = dst["model.embed_tokens.weight"]

    for i in range(cfg.n_layers):
        p_in = f"layers.{i}"
        p_out = f"model.layers.{i}"
        mapping = {
            f"{p_in}.input_layernorm.weight": f"{p_out}.input_layernorm.weight",
            f"{p_in}.post_attention_layernorm.weight": f"{p_out}.post_attention_layernorm.weight",
            f"{p_in}.self_attn.q_proj.weight": f"{p_out}.self_attn.q_proj.weight",
            f"{p_in}.self_attn.k_proj.weight": f"{p_out}.self_attn.k_proj.weight",
            f"{p_in}.self_attn.v_proj.weight": f"{p_out}.self_attn.v_proj.weight",
            f"{p_in}.self_attn.o_proj.weight": f"{p_out}.self_attn.o_proj.weight",
            f"{p_in}.mlp.gate_proj.weight": f"{p_out}.mlp.gate_proj.weight",
            f"{p_in}.mlp.up_proj.weight": f"{p_out}.mlp.up_proj.weight",
            f"{p_in}.mlp.down_proj.weight": f"{p_out}.mlp.down_proj.weight",
        }
        for k_src, k_dst in mapping.items():
            if k_src not in src:
                raise KeyError(f"Missing expected Optimus weight key: {k_src}")
            dst[k_dst] = _cast(src[k_src])

    return dst


def build_hf_llama_config(model_cfg: OptimusConfig, export_dtype: torch.dtype) -> Any:
    """Create a Hugging Face LlamaConfig matching OptimusConfig."""
    from transformers import LlamaConfig

    return LlamaConfig(
        vocab_size=model_cfg.vocab_size,
        hidden_size=model_cfg.d_model,
        intermediate_size=model_cfg.intermediate_size,
        num_hidden_layers=model_cfg.n_layers,
        num_attention_heads=model_cfg.n_heads,
        num_key_value_heads=model_cfg.n_kv_heads,
        hidden_act="silu",
        max_position_embeddings=model_cfg.max_seq_len,
        initializer_range=model_cfg.initializer_range,
        rms_norm_eps=model_cfg.norm_eps,
        use_cache=True,
        bos_token_id=50_256,
        eos_token_id=50_256,
        tie_word_embeddings=model_cfg.tie_word_embeddings,
        rope_theta=model_cfg.rope_theta,
        attention_bias=model_cfg.attention_bias,
        mlp_bias=model_cfg.mlp_bias,
        torch_dtype=export_dtype,
        architectures=["LlamaForCausalLM"],
    )


def export_to_huggingface(
    optimus_model: OptimusModel,
    export_dir: str | Path,
    export_dtype_str: str = "bfloat16",
    tokenizer_source: str = "gpt2",
    verify_logits: bool = True,
) -> Dict[str, Any]:
    """Export OptimusModel to Hugging Face LlamaForCausalLM and verify reload."""
    from transformers import AutoTokenizer, LlamaForCausalLM

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if export_dtype_str not in dtype_map:
        raise ValueError(f"Unsupported export_dtype {export_dtype_str!r}")
    export_dtype = dtype_map[export_dtype_str]

    out_path = Path(export_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    hf_cfg = build_hf_llama_config(optimus_model.config, export_dtype=export_dtype)
    hf_model = LlamaForCausalLM(hf_cfg)
    hf_sd = optimus_to_hf_state_dict(optimus_model, target_dtype=export_dtype)

    missing, unexpected = hf_model.load_state_dict(hf_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"HF state_dict load mismatch: missing={missing}, unexpected={unexpected}")
    if optimus_model.config.tie_word_embeddings:
        hf_model.tie_weights()
        if hf_model.lm_head.weight.data_ptr() != hf_model.model.embed_tokens.weight.data_ptr():
            raise RuntimeError("HF LlamaForCausalLM lm_head and embed_tokens failed to tie!")

    hf_model.to(export_dtype)
    hf_model.save_pretrained(out_path, safe_serialization=True)

    tok_saved = False
    try:
        hf_tok = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
        hf_tok.save_pretrained(out_path)
        tok_saved = True
    except Exception as exc:
        print(
            f"[export] Warning: could not download/save HF tokenizer '{tokenizer_source}' "
            f"({type(exc).__name__}: {exc}). Model weights and config were saved."
        )

    # Reload verification from saved directory.
    reloaded = LlamaForCausalLM.from_pretrained(out_path, torch_dtype=torch.float32)
    reloaded.eval()
    if optimus_model.config.tie_word_embeddings:
        reloaded.tie_weights()

    max_abs_diff = None
    mean_abs_diff = None
    if verify_logits:
        # Compare in FP32 on CPU for deterministic numerical verification.
        ref_model = OptimusModel(optimus_model.config)
        ref_model.load_state_dict(strip_compiled_prefix(optimus_model.state_dict()), strict=True)
        ref_model.tie_weights()
        ref_model.eval()
        test_ids = torch.randint(0, optimus_model.config.vocab_size, (2, 24), dtype=torch.long)
        with torch.no_grad():
            opt_logits, _ = ref_model(test_ids, use_cache=False)
            hf_logits = reloaded(test_ids).logits
            assert opt_logits is not None
            diff = (opt_logits.to(torch.float32) - hf_logits.to(torch.float32)).abs()
            max_abs_diff = float(diff.max().item())
            mean_abs_diff = float(diff.mean().item())

        tol = 1e-4 if export_dtype == torch.float32 else 0.1
        if max_abs_diff > tol:
            raise RuntimeError(
                f"HF export logit mismatch exceeded tolerance ({max_abs_diff:.6e} > {tol})!"
            )

    reloaded_tok_ok = False
    if tok_saved:
        reloaded_tok = AutoTokenizer.from_pretrained(out_path, use_fast=True)
        sample_enc = reloaded_tok("Optimus language model test", return_tensors="pt")
        reloaded_tok_ok = sample_enc["input_ids"].shape[1] > 0

    return {
        "export_dir": str(out_path),
        "export_dtype": export_dtype_str,
        "hf_model_type": hf_cfg.model_type,
        "num_parameters": int(sum(p.numel() for p in reloaded.parameters())),
        "tokenizer_saved": tok_saved,
        "tokenizer_reloaded": reloaded_tok_ok,
        "logit_max_abs_diff": max_abs_diff,
        "logit_mean_abs_diff": mean_abs_diff,
        "reload_verified": True,
    }


def generate_samples(
    model: OptimusModel,
    prompts: List[str],
    tokenizer: GPT2TokenizerAdapter,
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> List[Dict[str, str]]:
    """Generate continuations for a list of prompts."""
    model.eval()
    results: List[Dict[str, str]] = []
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    for idx, prompt in enumerate(prompts, start=1):
        prompt_ids = tokenizer.encode_batch([prompt])[0]
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out_ids = model.generate(
                    inp,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k if top_k > 0 else None,
                    top_p=top_p if 0.0 < top_p < 1.0 else None,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
        else:
            out_ids = model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k if top_k > 0 else None,
                top_p=top_p if 0.0 < top_p < 1.0 else None,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

        generated_ids = out_ids[0, len(prompt_ids) :].tolist()
        if tokenizer.eos_token_id in generated_ids:
            eos_pos = generated_ids.index(tokenizer.eos_token_id)
            generated_ids = generated_ids[:eos_pos]
        completion = tokenizer.decode(generated_ids)
        results.append(
            {
                "index": str(idx),
                "prompt": prompt,
                "completion": completion,
                "full_text": prompt + completion,
                "prompt_tokens": str(len(prompt_ids)),
                "generated_tokens": str(len(generated_ids)),
            }
        )
    return results


def evaluate_and_export(
    checkpoint_path: Optional[str] = None,
    checkpoint_dir: str = "checkpoints",
    data_dir: str = "data",
    output_dir: str = "outputs",
    export_dir: Optional[str] = None,
    batch_size: int = 16,
    max_val_batches: Optional[int] = None,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    export_dtype: str = "bfloat16",
    tokenizer_backend: str = "auto",
    skip_val: bool = False,
    skip_export: bool = False,
) -> Dict[str, Any]:
    """Run full checkpoint evaluation, generation, and HF Llama export."""
    t0 = time.time()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if checkpoint_path is None:
        ckpt_dir_p = Path(checkpoint_dir)
        best_p = ckpt_dir_p / "best.pt"
        resolved = best_p if best_p.exists() else find_latest_checkpoint(ckpt_dir_p)
        if resolved is None:
            raise FileNotFoundError(
                f"No checkpoint found in {ckpt_dir_p}. Specify --checkpoint explicitly."
            )
    else:
        resolved = Path(checkpoint_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    print(f"[eval] Loading checkpoint: {resolved} (device={device}, dtype={amp_dtype})")

    model, model_cfg, ckpt_meta = load_optimus_from_checkpoint(resolved, device=device)
    param_info = model.count_parameters()
    print(
        f"[eval] Restored {model_cfg.model_name}: params={param_info['total']:,}, "
        f"step={ckpt_meta.get('global_step', 0):,}, "
        f"tokens_processed={ckpt_meta.get('tokens_processed', 0):,}"
    )

    val_loss = None
    perplexity = None
    val_tokens_eval = 0
    if not skip_val:
        sdpa_backends, sdpa_desc = detect_sdpa_backend(
            device=device, dtype=amp_dtype, head_dim=model_cfg.head_dim, preference="auto"
        )
        print(f"[eval] SDPA backend: {sdpa_desc}")
        with ShardedTokenDataset(data_dir, split="val", seq_len=model_cfg.max_seq_len) as val_ds:
            max_b = max_val_batches if (max_val_batches and max_val_batches > 0) else None
            if max_b is None:
                max_b = max(1, (val_ds.total_tokens - 1) // (model_cfg.max_seq_len * batch_size))
            val_loss, val_tokens_eval = evaluate_loss(
                model=model,
                val_ds=val_ds,
                batch_size=batch_size,
                max_batches=max_b,
                device=device,
                amp_dtype=amp_dtype,
                sdpa_backends=sdpa_backends,
            )
            perplexity = math.exp(min(val_loss, 20.0))
        print(
            f"[eval] Validation loss={val_loss:.4f} | perplexity={perplexity:.2f} | "
            f"tokens={val_tokens_eval:,}"
        )

    tokenizer = GPT2TokenizerAdapter(backend=tokenizer_backend)
    samples = generate_samples(
        model=model,
        prompts=DEFAULT_PROMPTS,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        amp_dtype=amp_dtype,
    )

    samples_path = out_root / "samples.txt"
    with open(samples_path, "w", encoding="utf-8") as f:
        f.write(f"Optimus Evaluation Samples (checkpoint: {resolved})\n")
        f.write(
            f"global_step={ckpt_meta.get('global_step', 0)} | "
            f"tokens_processed={ckpt_meta.get('tokens_processed', 0)} | "
            f"temp={temperature}, top_k={top_k}, top_p={top_p}\n"
        )
        f.write("=" * 80 + "\n\n")
        for s in samples:
            f.write(f"[Prompt {s['index']}] ({s['prompt_tokens']} tok -> +{s['generated_tokens']} tok)\n")
            f.write(s["full_text"] + "\n")
            f.write("-" * 80 + "\n\n")
    print(f"[eval] Saved {len(samples)} generated samples to {samples_path}")

    export_report = None
    if not skip_export:
        hf_out = Path(export_dir) if export_dir else (out_root / "hf_optimus_200m")
        print(f"[eval] Exporting Hugging Face LlamaForCausalLM to {hf_out} ({export_dtype})...")
        export_report = export_to_huggingface(
            optimus_model=model,
            export_dir=hf_out,
            export_dtype_str=export_dtype,
            verify_logits=True,
        )
        print(
            f"[eval] HF export verified: max_logit_diff={export_report['logit_max_abs_diff']:.3e}, "
            f"tokenizer_saved={export_report['tokenizer_saved']}"
        )

    report: Dict[str, Any] = {
        "checkpoint": str(resolved),
        "model_name": model_cfg.model_name,
        "model_config": model_cfg.to_dict(),
        "total_parameters": param_info["total"],
        "global_step": ckpt_meta.get("global_step"),
        "tokens_processed": ckpt_meta.get("tokens_processed"),
        "is_dry_run_checkpoint": ckpt_meta.get("is_dry_run"),
        "full_pretraining_complete": ckpt_meta.get("full_pretraining_complete"),
        "validation_loss": val_loss,
        "perplexity": perplexity,
        "val_tokens_evaluated": val_tokens_eval,
        "sampling": {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
        },
        "samples_file": str(samples_path),
        "hf_export": export_report,
        "elapsed_seconds": time.time() - t0,
    }
    report_path = out_root / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[eval] Saved evaluation report to {report_path}")
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Optimus checkpoint and export to Hugging Face")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--export-dir", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-val-batches", type=int, default=0, help="0 = full val split")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--export-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--tokenizer", choices=["auto", "tiktoken", "hf"], default="auto")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    report = evaluate_and_export(
        checkpoint_path=args.checkpoint,
        checkpoint_dir=args.checkpoint_dir,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        export_dir=args.export_dir,
        batch_size=args.batch_size,
        max_val_batches=args.max_val_batches,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        export_dtype=args.export_dtype,
        tokenizer_backend=args.tokenizer,
        skip_val=args.skip_val,
        skip_export=args.skip_export,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
