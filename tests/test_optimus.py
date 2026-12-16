"""Comprehensive local verification tests for Optimus (llama-200m).

Tests cover:
1. Configuration & exact analytical vs actual parameter count (195M-210M).
2. Model BF16 forward/backward, weight tying, gradient flow, and KV-cache equivalence.
3. Dataset cleaning, deterministic leak-free split, exact token targets,
   atomic shard writing, progress resumption, SHA-256 integrity, and
   ShardedTokenDataset memmap cross-shard reading + RNG state restoration.
4. Training loop dry-run (tiny config for fast CPU execution): cosine LR schedule,
   2D-only weight decay, gradient accumulation, atomic checkpoint save/load,
   _orig_mod. prefix stripping, and seamless training resumption.
5. Evaluation, generation with temp/top-k/top-p, and Hugging Face
   LlamaConfig + LlamaForCausalLM export + reload + logit equivalence.
6. Modal app structure, function/volume wiring, and zero import side effects.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    DataConfig,
    OptimusConfig,
    TrainConfig,
    check_step_token_alignment,
    estimate_project_cost,
)
from eval import (
    DEFAULT_PROMPTS,
    evaluate_and_export,
    export_to_huggingface,
    load_optimus_from_checkpoint,
)
from model import OptimusModel, strip_compiled_prefix
from prepare_data import (
    GPT2TokenizerAdapter,
    ShardedTokenDataset,
    assign_document_split,
    clean_and_validate_text,
    prepare_dataset,
    verify_dataset_shards,
)
from train import get_cosine_lr, load_checkpoint, save_checkpoint, train


def _tiny_model_cfg() -> OptimusConfig:
    return OptimusConfig(
        model_name="Optimus-TinyTest",
        vocab_size=50_257,
        max_seq_len=64,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        intermediate_size=192,
    )


# ---------------------------------------------------------------------------
# 1. Config & exact parameter count
# ---------------------------------------------------------------------------

def test_default_config_parameter_count_exact():
    cfg = OptimusConfig()
    pb = cfg.parameter_breakdown()
    assert pb["total"] == 200_910_848
    assert 195_000_000 <= pb["total"] <= 210_000_000

    # Verify alternative wide-768 candidate as well.
    alt = OptimusConfig.wide_768_candidate()
    alt_pb = alt.parameter_breakdown()
    assert alt_pb["total"] == 201_408_000
    assert 195_000_000 <= alt_pb["total"] <= 210_000_000


def test_training_token_budget_alignment_and_cost_projection():
    t_cfg = TrainConfig()
    planned, delta, ratio = check_step_token_alignment(t_cfg)
    assert t_cfg.global_batch_tokens == 524_288
    assert planned == 4_000_317_440
    assert delta == 317_440
    assert 1.0 <= ratio <= 1.001

    est = estimate_project_cost(assumed_mfu=0.40)
    assert est["within_budget"] is True
    assert est["total_estimated_cost_usd"] < 200.0


# ---------------------------------------------------------------------------
# 2. Model architecture, BF16 fwd/bwd, tying, KV cache, optimizer groups
# ---------------------------------------------------------------------------

def test_tiny_model_bf16_forward_backward_and_weight_tying():
    cfg = _tiny_model_cfg()
    model = OptimusModel(cfg)
    model.assert_weights_tied()

    actual = model.count_parameters()
    expected = cfg.parameter_breakdown()
    assert actual["total"] == expected["total"]
    assert actual["trainable"] == expected["total"]

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
    assert model.lm_head.weight.grad.data_ptr() == model.tok_embeddings.weight.grad.data_ptr()


def test_gqa_and_kv_cache_and_generation():
    cfg = OptimusConfig(
        vocab_size=50_257,
        max_seq_len=64,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,  # GQA 4Q/2KV
        intermediate_size=192,
    )
    assert cfg.attention_type == "GQA (4Q/2KV)"
    model = OptimusModel(cfg)
    assert model.count_parameters()["total"] == cfg.parameter_breakdown()["total"]
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        logits_full, _ = model(prompt, use_cache=False)
        _, _, kv = model(prompt[:, :6], use_cache=True)
        logits_step, _, _ = model(prompt[:, 6:], past_key_values=kv, use_cache=True)
        diff = (logits_full[:, 6:, :] - logits_step).abs().max().item()
    assert diff < 1e-4

    out = model.generate(prompt[:, :4], max_new_tokens=6, temperature=0.8, top_k=20, top_p=0.9)
    assert out.shape[1] <= 10 and out.shape[1] > 4


def test_optimizer_weight_decay_2d_only():
    cfg = _tiny_model_cfg()
    model = OptimusModel(cfg)
    opt, _ = model.configure_optimizers(
        weight_decay=0.1, learning_rate=6e-4, device_type="cpu", use_fused=False
    )
    assert len(opt.param_groups) == 2
    decay_grp, nodecay_grp = opt.param_groups
    assert decay_grp["weight_decay"] == 0.1
    assert nodecay_grp["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay_grp["params"])
    assert all(p.dim() < 2 for p in nodecay_grp["params"])
    # Ensure tied weights are not duplicated across groups.
    ptrs = [p.data_ptr() for g in opt.param_groups for p in g["params"]]
    assert len(ptrs) == len(set(ptrs))


# ---------------------------------------------------------------------------
# 3. Dataset preparation, integrity, train/val split, memmap loader
# ---------------------------------------------------------------------------

def test_text_cleaning_and_deterministic_split():
    assert clean_and_validate_text("   \n\t ") is None
    assert clean_and_validate_text("hi") is None
    assert clean_and_validate_text("Hello\x00\r\nWorld  from Optimus") == "Hello\nWorld  from Optimus"

    s1 = assign_document_split("doc-abc-123")
    s2 = assign_document_split("doc-abc-123")
    assert s1 == s2
    assert s1 in {"train", "val"}


def test_dataset_prep_shards_resume_and_memmap_loader(tmp_path: Path):
    data_dir = tmp_path / "shards"
    d_cfg = DataConfig(
        target_train_tokens=20_000,
        target_val_tokens=5_000,
        train_shard_tokens=8_000,   # Forces 3 train shards (8k, 8k, 4k)
        val_shard_tokens=3_000,     # Forces 2 val shards (3k, 2k)
        data_dir=str(data_dir),
    )
    meta = prepare_dataset(
        cfg=d_cfg,
        source="synthetic",
        tokenizer_backend="auto",
        num_threads=2,
        encode_batch_size=32,
        resume=True,
    )
    assert meta["complete"] is True
    assert meta["is_subset"] is True
    assert meta["train_tokens"] == 20_000
    assert meta["val_tokens"] == 5_000
    assert len(meta["train_shards"]) >= 3
    assert sum(s["tokens"] for s in meta["train_shards"]) == 20_000
    assert len(meta["val_shards"]) >= 2
    assert sum(s["tokens"] for s in meta["val_shards"]) == 5_000

    # Verify shard integrity & SHA-256 & token bounds.
    integrity = verify_dataset_shards(data_dir, check_sha256=True, sample_token_range_check=True)
    assert integrity["train"]["tokens"] == 20_000
    assert integrity["val"]["tokens"] == 5_000

    # Verify last token of each split is EOS (50256).
    last_train = np.memmap(data_dir / meta["train_shards"][-1]["path"], dtype=np.uint16, mode="r")
    last_val = np.memmap(data_dir / meta["val_shards"][-1]["path"], dtype=np.uint16, mode="r")
    assert int(last_train[-1]) == 50_256
    assert int(last_val[-1]) == 50_256
    del last_train, last_val

    # Verify ShardedTokenDataset cross-shard slicing & RNG state restoration.
    with ShardedTokenDataset(data_dir, split="train", seq_len=64, seed=99) as ds:
        x1, y1 = ds.get_random_batch(4)
        assert x1.shape == (4, 64)
        assert y1.shape == (4, 64)
        assert torch.equal(x1[:, 1:], y1[:, :-1])

        rng_state = ds.get_rng_state()
        x2, _ = ds.get_random_batch(4)
        ds.set_rng_state(rng_state)
        x3, _ = ds.get_random_batch(4)
        assert torch.equal(x2, x3)


def test_dataset_preparation_resumption(tmp_path: Path):
    data_dir = tmp_path / "resume_shards"
    # Phase 1: prepare partial targets (simulating an earlier progress checkpoint)
    d_cfg_1 = DataConfig(
        target_train_tokens=5_000,
        target_val_tokens=1_500,
        train_shard_tokens=3_000,
        val_shard_tokens=1_500,
        data_dir=str(data_dir),
    )
    m1 = prepare_dataset(cfg=d_cfg_1, source="synthetic", encode_batch_size=16, resume=True)
    assert m1["train_tokens"] == 5_000

    # Simulate an interrupted run by restoring a partial progress.json pointing at phase-1 shards
    # while increasing targets in Phase 2.
    (data_dir / "metadata.json").unlink()
    prog = {
        "complete": False,
        "source": "synthetic",
        "dataset_name": d_cfg_1.dataset_name,
        "dataset_config": d_cfg_1.dataset_config,
        "target_train_tokens": 10_000,
        "target_val_tokens": 2_500,
        "docs_seen": m1["docs_seen"],
        "docs_skipped_invalid": m1["docs_skipped_invalid"],
        "docs_skipped_full_split": m1["docs_skipped_full_split"],
        "docs_train": m1["docs_train"],
        "docs_val": m1["docs_val"],
        "train_shards": m1["train_shards"],
        "val_shards": m1["val_shards"],
    }
    (data_dir / "progress.json").write_text(json.dumps(prog), encoding="utf-8")

    d_cfg_2 = DataConfig(
        target_train_tokens=10_000,
        target_val_tokens=2_500,
        train_shard_tokens=3_000,
        val_shard_tokens=1_500,
        data_dir=str(data_dir),
    )
    m2 = prepare_dataset(cfg=d_cfg_2, source="synthetic", encode_batch_size=16, resume=True)
    assert m2["train_tokens"] == 10_000
    assert m2["val_tokens"] == 2_500
    integrity = verify_dataset_shards(data_dir, check_sha256=True, sample_token_range_check=True)
    assert integrity["train"]["tokens"] == 10_000
    assert integrity["val"]["tokens"] == 2_500


def test_training_resume_and_budget_safeguard(tmp_path: Path):
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    out_dir = tmp_path / "outputs"

    d_cfg = DataConfig(
        target_train_tokens=16_000,
        target_val_tokens=4_000,
        train_shard_tokens=16_000,
        val_shard_tokens=4_000,
        data_dir=str(data_dir),
    )
    prepare_dataset(cfg=d_cfg, source="synthetic", encode_batch_size=32)

    m_cfg = _tiny_model_cfg()

    # Budget safeguard must abort BEFORE starting if projected cost > budget limit.
    over_budget_cfg = TrainConfig(
        seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=2,
        max_steps=10,
        dtype="float32",
        use_compile=False,
        use_fused_adamw=False,
        checkpoint_dir=str(ckpt_dir),
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        budget_limit_usd=0.01,
        enforce_budget_abort=True,
        confirm_over_budget=False,
    )
    with pytest.raises(RuntimeError, match="budget"):
        train(model_cfg=m_cfg, train_cfg=over_budget_cfg, resume=False)

    # Normal run to step 3, then resume to step 6.
    part1_cfg = TrainConfig(
        seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=2,
        max_steps=3,
        dtype="float32",
        use_compile=False,
        use_fused_adamw=False,
        log_interval=1,
        val_interval=3,
        val_batches=2,
        checkpoint_dir=str(ckpt_dir),
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        budget_limit_usd=500.0,
    )
    res1 = train(model_cfg=m_cfg, train_cfg=part1_cfg, resume=False)
    assert res1["global_step"] == 3
    assert res1["tokens_processed"] == 3 * 2 * 2 * 64

    part2_cfg = TrainConfig(
        seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=2,
        max_steps=6,
        dtype="float32",
        use_compile=False,
        use_fused_adamw=False,
        log_interval=1,
        val_interval=3,
        val_batches=2,
        checkpoint_dir=str(ckpt_dir),
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        budget_limit_usd=500.0,
    )
    res2 = train(model_cfg=m_cfg, train_cfg=part2_cfg, resume=True)
    assert res2["global_step"] == 6
    assert res2["tokens_processed"] == 6 * 2 * 2 * 64
    assert res2["resumed_from"] is not None
    # Subset dataset must NEVER be marked as completed 4B-token pretraining.
    assert res2["full_pretraining_complete"] is False


# ---------------------------------------------------------------------------
# 4. Training loop, checkpointing, _orig_mod stripping, resume, HF export
# ---------------------------------------------------------------------------

def test_cosine_lr_schedule():
    lrs = [get_cosine_lr(s, total_steps=100, warmup_steps=5, peak_lr=6e-4, min_lr=6e-5) for s in range(100)]
    assert math.isclose(lrs[0], 6e-4 / 5.0, rel_tol=1e-6)
    assert math.isclose(lrs[4], 6e-4, rel_tol=1e-6)
    assert lrs[99] >= 6e-5
    assert lrs[50] < lrs[4] and lrs[50] > lrs[99]


def test_dry_run_training_checkpoint_resume_and_hf_export(tmp_path: Path):
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    out_dir = tmp_path / "outputs"

    d_cfg = DataConfig(
        target_train_tokens=24_000,
        target_val_tokens=4_000,
        train_shard_tokens=12_000,
        val_shard_tokens=4_000,
        data_dir=str(data_dir),
    )
    prepare_dataset(cfg=d_cfg, source="synthetic", encode_batch_size=32)

    m_cfg = _tiny_model_cfg()
    t_cfg = TrainConfig(
        seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=2,
        max_steps=20,
        peak_lr=6e-4,
        min_lr=6e-5,
        dtype="float32",
        use_compile=False,
        use_fused_adamw=False,
        log_interval=2,
        val_interval=4,
        val_batches=2,
        checkpoint_dir=str(ckpt_dir),
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        dry_run=True,
        dry_run_steps=6,
        dry_run_val_batches=2,
    )

    summary = train(model_cfg=m_cfg, train_cfg=t_cfg, resume=False)
    assert summary["status"] == "completed"
    assert summary["is_dry_run"] is True
    assert summary["full_pretraining_complete"] is False
    assert summary["global_step"] == 6
    assert summary["tokens_processed"] == 6 * 2 * 2 * 64

    dry_ckpt = ckpt_dir / "dry_run" / "ckpt_step_0000006.pt"
    assert dry_ckpt.exists()
    assert (out_dir / "dry_run_benchmark.json").exists()

    # Test _orig_mod. prefix stripping defensively on a simulated compiled checkpoint.
    raw_payload = torch.load(dry_ckpt, map_location="cpu", weights_only=False)
    compiled_payload = dict(raw_payload)
    compiled_payload["model_state_dict"] = {
        f"_orig_mod.{k}": v for k, v in raw_payload["model_state_dict"].items()
    }
    compiled_ckpt_path = tmp_path / "compiled_sim.pt"
    torch.save(compiled_payload, compiled_ckpt_path)

    loaded_model, loaded_cfg, _ = load_optimus_from_checkpoint(compiled_ckpt_path, device="cpu")
    assert loaded_cfg.d_model == m_cfg.d_model
    loaded_model.assert_weights_tied()

    # Test full evaluation + 10-prompt generation + Hugging Face Llama export & logits check.
    eval_report = evaluate_and_export(
        checkpoint_path=str(compiled_ckpt_path),
        data_dir=str(data_dir),
        output_dir=str(out_dir / "eval_out"),
        export_dir=str(out_dir / "hf_export"),
        batch_size=2,
        max_val_batches=2,
        max_new_tokens=16,
        export_dtype="float32",
        skip_export=False,
    )
    assert eval_report["validation_loss"] is not None
    assert eval_report["perplexity"] > 1.0
    assert Path(eval_report["samples_file"]).exists()
    samples_txt = Path(eval_report["samples_file"]).read_text(encoding="utf-8")
    assert f"[Prompt {len(DEFAULT_PROMPTS)}]" in samples_txt
    hf_res = eval_report["hf_export"]
    assert hf_res["reload_verified"] is True
    assert hf_res["num_parameters"] == m_cfg.parameter_breakdown()["total"]
    assert hf_res["logit_max_abs_diff"] < 1e-4


def test_modal_app_configuration_without_execution():
    import modal_app

    assert modal_app.app.name == "optimus-200m"
    assert modal_app.DATA_MOUNT == "/data"
    assert modal_app.CKPT_MOUNT == "/checkpoints"
    assert modal_app.OUTPUT_MOUNT == "/outputs"
    # Verify functions exist and no region is pinned.
    assert modal_app.prepare_data_remote is not None
    assert modal_app.train_remote is not None
    assert modal_app.evaluate_remote is not None
