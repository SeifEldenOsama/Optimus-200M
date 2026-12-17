"""Supervised Fine-Tuning (SFT) pipeline to convert Optimus-200M into an Instruct model.

Preserves all pretraining modules and checkpoints intact; reads either:
  - A published Hugging Face model repo / local HF folder (default: SeifElden2342532/optimus-200m)
  - Or a raw Optimus PyTorch checkpoint (e.g. checkpoints/ckpt_step_0007630.pt)

Key features:
- Clean chat format matching GPT-2 BPE without resizing embeddings:
    ### System: ... / ### User: ... / ### Assistant: ...<|endoftext|>
- Installs a standard Jinja2 `chat_template` on the saved tokenizer so
  `tokenizer.apply_chat_template(...)` works out of the box after export.
- Strict prompt & padding loss masking (`labels = -100` on system/user/pad tokens;
  loss computed strictly on assistant responses + final `<|endoftext|>` EOS).
- Exact token-weighted cross-entropy across gradient accumulation microbatches.
- Length-bucketed dynamic padding (zero cross-example attention leakage).
- Supports HuggingFaceTB/smoltalk, yahma/alpaca-cleaned, generic chat/messages
  datasets, and local JSONL files (for offline tests and custom data).
- Evaluates SFT validation loss, generates 10 chat-templated instruction samples,
  saves Hugging Face `LlamaForCausalLM` + tokenizer (`safetensors`), and verifies reload.

Usage:
    # Local smoke test with JSONL
    python sft.py --base-model ./outputs/hf_optimus_200m --dataset local --local-path my_sft.jsonl

    # Modal cloud H100 SFT (recommended)
    modal run modal_app.py::sft
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from config import MODAL_CPU_CORE_PER_SEC, MODAL_H100_SXM5_PER_SEC, MODAL_MEMORY_GIB_PER_SEC


# Jinja2 chat template matching encode_messages_for_sft() token-for-token.
OPTIMUS_CHAT_TEMPLATE: str = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ '### System:\n' + message['content'].strip() + '\n\n' }}"
    "{% elif message['role'] == 'user' %}"
    "{{ ('\n\n' if not loop.first and messages[loop.index0 - 1]['role'] == 'assistant' else '') "
    "+ '### User:\n' + message['content'].strip() + '\n\n### Assistant:\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ message['content'].strip() + eos_token }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '' }}{% endif %}"
)

DEFAULT_INSTRUCT_PROMPTS: List[List[Dict[str, str]]] = [
    [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "How are you?"}],
    [{"role": "user", "content": "What is the capital of Egypt?"}],
    [{"role": "user", "content": "Explain how photosynthesis converts sunlight into chemical energy in 3 bullet points."}],
    [{"role": "user", "content": "Why does a hash table achieve O(1) average lookup time?"}],
    [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}],
    [{"role": "user", "content": "Summarize the difference between renewable solar energy and wind energy."}],
    [{"role": "user", "content": "Solve for x: 3x + 7 = 22. Show the steps briefly."}],
    [{"role": "system", "content": "You are a concise science tutor."}, {"role": "user", "content": "What causes ocean tides on Earth?"}],
    [{"role": "user", "content": "List three practical tips for writing clean, maintainable Python code."}],
    [{"role": "user", "content": "Give a brief two-sentence overview of why the Roman Republic became the Roman Empire."}],
    [{"role": "user", "content": "Write a short opening paragraph for a story set in an observatory in the Atacama Desert."}],
]


@dataclass
class SFTConfig:
    """Hyperparameters and paths for Optimus Supervised Fine-Tuning."""

    base_model: str = "SeifElden2342532/optimus-200m"
    dataset_name: str = "HuggingFaceTB/smoltalk"
    dataset_config: Optional[str] = "all"
    dataset_split: str = "train"
    local_path: Optional[str] = None
    max_samples: int = 50_000
    val_samples: int = 1_000
    max_seq_len: int = 2_048

    # Optional conversational mixture (prevents rare subsets like everyday-conversations
    # from being starved when subsampling a large 1M+ mixture).
    include_everyday: bool = True
    everyday_dataset_name: str = "HuggingFaceTB/smoltalk"
    everyday_dataset_config: Optional[str] = "everyday-conversations"
    everyday_split: str = "train"
    everyday_local_path: Optional[str] = None
    everyday_max_samples: int = 0       # 0 = load all (~2.26k rows)
    everyday_repeat: int = 3            # Upsample everyday_train in mixture (~13% at 50k total)
    everyday_val_ratio: float = 0.05    # Held out cleanly BEFORE upsampling

    # Optimization (conservative full-parameter SFT)
    epochs: int = 2
    max_steps: int = 0                 # 0 = run full `epochs`; >0 = cap steps
    micro_batch_size: int = 8
    grad_accum_steps: int = 8          # Global batch = 64 conversations
    learning_rate: float = 3e-5
    min_lr: float = 3e-6
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    use_fused_adamw: bool = True

    # Logging, eval & outputs (kept isolated from pretraining artifacts)
    log_interval: int = 10
    val_interval: int = 200
    save_interval_steps: int = 400
    checkpoint_dir: str = "checkpoints/sft"
    output_dir: str = "outputs/sft"
    export_dir: str = "outputs/hf_optimus_200m_instruct"
    export_dtype: str = "bfloat16"
    seed: int = 42

    # Cost tracking
    gpu_price_per_sec: float = MODAL_H100_SXM5_PER_SEC
    cpu_cores: float = 8.0
    memory_gib: float = 32.0

    @property
    def global_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps

    @property
    def container_cost_per_sec(self) -> float:
        return (
            self.gpu_price_per_sec
            + self.cpu_cores * MODAL_CPU_CORE_PER_SEC
            + self.memory_gib * MODAL_MEMORY_GIB_PER_SEC
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Chat normalization, tokenization, and strict prompt loss masking
# ---------------------------------------------------------------------------

def _sanitize_text(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    # Strip literal EOS token text from user/assistant strings so raw text
    # cannot inject premature <|endoftext|> boundaries inside a turn.
    return text.replace("<|endoftext|>", "").strip()


def extract_messages(example: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Normalize diverse HF SFT schemas into [{'role': ..., 'content': ...}]."""
    # 1. Standard chat schema: {"messages": [{"role": ..., "content": ...}, ...]}
    if isinstance(example.get("messages"), list):
        msgs: List[Dict[str, str]] = []
        for item in example["messages"]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip().lower()
            if role in {"human", "prompter"}:
                role = "user"
            elif role in {"gpt", "bot", "model"}:
                role = "assistant"
            if role not in {"system", "user", "assistant"}:
                continue
            content = _sanitize_text(item.get("content", ""))
            if content:
                msgs.append({"role": role, "content": content})
        if any(m["role"] == "assistant" for m in msgs) and any(m["role"] == "user" for m in msgs):
            return msgs
        return None

    # 2. ShareGPT schema: {"conversations": [{"from": ..., "value": ...}, ...]}
    if isinstance(example.get("conversations"), list):
        converted = []
        for item in example["conversations"]:
            if not isinstance(item, dict):
                continue
            converted.append({"role": item.get("from", ""), "content": item.get("value", "")})
        return extract_messages({"messages": converted})

    # 3. Alpaca schema: {"instruction": ..., "input": ..., "output": ...}
    if "instruction" in example and "output" in example:
        instr = _sanitize_text(example.get("instruction", ""))
        inp = _sanitize_text(example.get("input", ""))
        out = _sanitize_text(example.get("output", ""))
        if not instr or not out:
            return None
        user_content = f"{instr}\n\n{inp}" if inp else instr
        msgs = []
        sys_txt = _sanitize_text(example.get("system", ""))
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        msgs.append({"role": "user", "content": user_content})
        msgs.append({"role": "assistant", "content": out})
        return msgs

    # 4. Prompt / Response schema
    for p_key in ("prompt", "question", "query"):
        for r_key in ("response", "completion", "answer", "chosen"):
            if p_key in example and r_key in example:
                prompt_txt = _sanitize_text(example[p_key])
                resp_txt = _sanitize_text(example[r_key])
                if prompt_txt and resp_txt:
                    return [
                        {"role": "user", "content": prompt_txt},
                        {"role": "assistant", "content": resp_txt},
                    ]

    return None


def encode_messages_for_sft(
    messages: List[Dict[str, str]],
    tokenizer: Any,
    max_seq_len: int,
) -> Optional[Dict[str, List[int]]]:
    """Tokenize multi-turn messages with -100 masking on all non-assistant tokens.

    Buffers consecutive non-assistant turns (system + user) into a single prompt
    string before tokenizing so GPT-2 BPE whitespace regex boundaries (`\\n\\n###`)
    match `tokenizer.apply_chat_template(...)` token-for-token.
    """
    eos_id = int(tokenizer.eos_token_id)
    input_ids: List[int] = []
    labels: List[int] = []

    pending_prompt_parts: List[str] = []
    prev_role: Optional[str] = None
    has_assistant_target = False

    def _flush_prompt() -> None:
        if not pending_prompt_parts:
            return
        prompt_str = "".join(pending_prompt_parts)
        pending_prompt_parts.clear()
        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        input_ids.extend(prompt_ids)
        labels.extend([-100] * len(prompt_ids))

    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"].strip()
        if not content:
            continue

        if role == "system":
            pending_prompt_parts.append(f"### System:\n{content}\n\n")
        elif role == "user":
            prefix = "\n\n" if (idx > 0 and prev_role == "assistant") else ""
            pending_prompt_parts.append(f"{prefix}### User:\n{content}\n\n### Assistant:\n")
        elif role == "assistant":
            _flush_prompt()
            if len(input_ids) >= max_seq_len:
                break
            resp_ids = tokenizer(content, add_special_tokens=False)["input_ids"] + [eos_id]
            input_ids.extend(resp_ids)
            labels.extend(resp_ids)
            has_assistant_target = True
        prev_role = role

        if len(input_ids) >= max_seq_len:
            break

    _flush_prompt()
    if not has_assistant_target:
        return None

    input_ids = input_ids[:max_seq_len]
    labels = labels[:max_seq_len]

    # Ensure at least one supervised label token remains after truncation and shifting.
    # Since HF shifts labels by 1 (labels[1:]), there must be >=1 non-(-100) token at index >= 1.
    if sum(1 for tok in labels[1:] if tok != -100) == 0:
        return None

    return {"input_ids": input_ids, "labels": labels}


# ---------------------------------------------------------------------------
# Dataset loading & length-bucketed collation
# ---------------------------------------------------------------------------

def _iter_dataset_records(
    dataset_name: str,
    dataset_config: Optional[str],
    split: str,
    local_path: Optional[str],
    target_records: int,
    seed: int,
) -> Iterable[Dict[str, Any]]:
    if dataset_name == "local" or local_path:
        if not local_path:
            raise ValueError("local_path is required when dataset_name='local'")
        p = Path(local_path)
        if not p.exists():
            raise FileNotFoundError(f"Local SFT dataset not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    from datasets import load_dataset

    use_streaming = target_records > 0
    ds_kwargs: Dict[str, Any] = {
        "path": dataset_name,
        "split": split,
        "streaming": use_streaming,
    }
    if dataset_config:
        ds_kwargs["name"] = dataset_config

    ds = load_dataset(**ds_kwargs)
    if use_streaming:
        ds = ds.shuffle(seed=seed, buffer_size=min(20_000, max(2_000, target_records)))
    for row in ds:
        yield row


def _iter_raw_sft_records(cfg: SFTConfig) -> Iterable[Dict[str, Any]]:
    total_needed = cfg.max_samples + cfg.val_samples if cfg.max_samples > 0 else 0
    return _iter_dataset_records(
        dataset_name=cfg.dataset_name,
        dataset_config=cfg.dataset_config,
        split=cfg.dataset_split,
        local_path=cfg.local_path,
        target_records=total_needed,
        seed=cfg.seed,
    )


def _should_mix_everyday(cfg: SFTConfig) -> bool:
    if not cfg.include_everyday or cfg.everyday_repeat <= 0:
        return False
    if cfg.everyday_local_path:
        return True
    # Keep local/offline datasets self-contained unless everyday_local_path is set.
    if cfg.dataset_name == "local" or cfg.local_path:
        return False
    # Do not duplicate if the primary dataset is already everyday-conversations.
    if (
        cfg.dataset_name == cfg.everyday_dataset_name
        and cfg.dataset_config == cfg.everyday_dataset_config
    ):
        return False
    return True


def _encode_stream(
    records: Iterable[Dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
    limit: Optional[int],
) -> Tuple[List[Dict[str, List[int]]], int, int]:
    encoded: List[Dict[str, List[int]]] = []
    seen = 0
    skipped = 0
    for raw in records:
        seen += 1
        msgs = extract_messages(raw)
        if msgs is None:
            skipped += 1
            continue
        item = encode_messages_for_sft(msgs, tokenizer=tokenizer, max_seq_len=max_seq_len)
        if item is None:
            skipped += 1
            continue
        encoded.append(item)
        if limit is not None and limit > 0 and len(encoded) >= limit:
            break
    return encoded, seen, skipped


def load_sft_splits(
    cfg: SFTConfig,
    tokenizer: Any,
    stats_out: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, List[int]]], List[Dict[str, List[int]]]]:
    """Tokenize, mix optional everyday-conversations, and split train/val cleanly."""
    t0 = time.time()
    target_total = (cfg.max_samples + cfg.val_samples) if cfg.max_samples > 0 else None

    primary_encoded, seen, skipped = _encode_stream(
        _iter_raw_sft_records(cfg),
        tokenizer=tokenizer,
        max_seq_len=cfg.max_seq_len,
        limit=target_total,
    )
    if len(primary_encoded) < 2:
        raise RuntimeError(
            f"Too few valid SFT examples loaded ({len(primary_encoded)} valid out of {seen} seen)."
        )

    rng = random.Random(cfg.seed)
    rng.shuffle(primary_encoded)

    primary_val_count = min(cfg.val_samples, max(1, len(primary_encoded) // 10))
    if cfg.val_samples == 0:
        primary_val_count = 0
    primary_val = primary_encoded[:primary_val_count]
    primary_train = primary_encoded[primary_val_count:]

    everyday_used = False
    ev_train_unique_count = 0
    ev_train_repeated_count = 0
    ev_val_count = 0

    if _should_mix_everyday(cfg):
        ev_limit = cfg.everyday_max_samples if cfg.everyday_max_samples > 0 else None
        ev_records = _iter_dataset_records(
            dataset_name="local" if cfg.everyday_local_path else cfg.everyday_dataset_name,
            dataset_config=None if cfg.everyday_local_path else cfg.everyday_dataset_config,
            split=cfg.everyday_split,
            local_path=cfg.everyday_local_path,
            target_records=cfg.everyday_max_samples,
            seed=cfg.seed + 101,
        )
        ev_encoded, ev_seen, ev_skipped = _encode_stream(
            ev_records, tokenizer=tokenizer, max_seq_len=cfg.max_seq_len, limit=ev_limit
        )
        seen += ev_seen
        skipped += ev_skipped
        if len(ev_encoded) >= 2:
            ev_rng = random.Random(cfg.seed + 101)
            ev_rng.shuffle(ev_encoded)

            if cfg.val_samples > 0:
                ev_val_cap = max(1, cfg.val_samples // 4)
                ev_val_n = min(ev_val_cap, max(1, int(round(len(ev_encoded) * cfg.everyday_val_ratio))))
                ev_val_n = min(ev_val_n, len(ev_encoded) - 1)
            else:
                ev_val_n = 0

            # Split everyday-conversations BEFORE repeating so zero conversations leak into val.
            ev_val = ev_encoded[:ev_val_n]
            ev_train_unique = ev_encoded[ev_val_n:]
            ev_train_repeated = ev_train_unique * cfg.everyday_repeat

            if cfg.max_samples > 0 and primary_train:
                max_ev_in_mix = max(1, cfg.max_samples // 2)
                if len(ev_train_repeated) > max_ev_in_mix:
                    ev_train_repeated = ev_train_repeated[:max_ev_in_mix]
                keep_primary = max(0, cfg.max_samples - len(ev_train_repeated))
                train_examples = primary_train[:keep_primary] + ev_train_repeated
            elif cfg.max_samples > 0:
                train_examples = ev_train_repeated[: cfg.max_samples]
            else:
                train_examples = primary_train + ev_train_repeated

            if cfg.val_samples > 0:
                keep_primary_val = max(0, cfg.val_samples - len(ev_val))
                val_examples = primary_val[:keep_primary_val] + ev_val
            else:
                val_examples = []

            everyday_used = True
            ev_train_unique_count = len(ev_train_unique)
            ev_train_repeated_count = len(ev_train_repeated)
            ev_val_count = len(ev_val)
            print(
                f"[sft-data] Mixed {ev_train_unique_count:,} unique everyday-conversations "
                f"(x{cfg.everyday_repeat} -> {ev_train_repeated_count:,} train, {ev_val_count:,} val)"
            )
        else:
            train_examples = primary_train[: cfg.max_samples] if cfg.max_samples > 0 else primary_train
            val_examples = primary_val
    else:
        train_examples = primary_train[: cfg.max_samples] if cfg.max_samples > 0 else primary_train
        val_examples = primary_val

    rng.shuffle(train_examples)
    rng.shuffle(val_examples)

    if stats_out is not None:
        stats_out.update(
            {
                "include_everyday": everyday_used,
                "everyday_dataset": (
                    f"{cfg.everyday_dataset_name} ({cfg.everyday_dataset_config})"
                    if everyday_used and not cfg.everyday_local_path
                    else (cfg.everyday_local_path if everyday_used else None)
                ),
                "everyday_repeat": cfg.everyday_repeat if everyday_used else 0,
                "everyday_train_unique": ev_train_unique_count,
                "everyday_train_repeated": ev_train_repeated_count,
                "everyday_val": ev_val_count,
            }
        )

    train_toks = sum(len(x["input_ids"]) for x in train_examples)
    sup_toks = sum(sum(1 for l in x["labels"] if l != -100) for x in train_examples)
    print(
        f"[sft-data] Loaded {len(train_examples):,} train / {len(val_examples):,} val examples "
        f"in {time.time() - t0:.1f}s (seen={seen:,}, skipped={skipped:,}) | "
        f"train_tokens={train_toks:,} (supervised={sup_toks:,}, "
        f"{100.0 * sup_toks / max(train_toks, 1):.1f}%)"
    )
    return train_examples, val_examples


def _collate_sft_batch(
    batch: List[Dict[str, List[int]]],
    pad_token_id: int,
    pad_multiple: int = 8,
    max_seq_len: int = 2_048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pad a microbatch dynamically and return (input_ids, attention_mask, labels, active_tokens)."""
    raw_max = max(len(ex["input_ids"]) for ex in batch)
    if pad_multiple > 1:
        padded_len = min(max_seq_len, ((raw_max + pad_multiple - 1) // pad_multiple) * pad_multiple)
    else:
        padded_len = raw_max
    padded_len = max(padded_len, raw_max)

    bsz = len(batch)
    input_ids = torch.full((bsz, padded_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, padded_len), dtype=torch.long)
    labels = torch.full((bsz, padded_len), -100, dtype=torch.long)

    active_tokens = 0
    for i, ex in enumerate(batch):
        ids = ex["input_ids"]
        lbls = ex["labels"]
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long)
        active_tokens += sum(1 for tok in lbls[1:] if tok != -100)

    return input_ids, attention_mask, labels, active_tokens


def _build_epoch_batches(
    examples: List[Dict[str, List[int]]],
    global_batch_size: int,
    seed: int,
    epoch: int,
) -> List[List[Dict[str, List[int]]]]:
    """Build length-bucketed global batches with randomized order."""
    rng = random.Random(seed + epoch)
    # Sort by length + small random jitter so padding overhead stays low while
    # batch composition varies across epochs.
    ordered = sorted(
        examples,
        key=lambda ex: len(ex["input_ids"]) + rng.randint(-64, 64),
    )
    batches = [
        ordered[i : i + global_batch_size]
        for i in range(0, len(ordered), global_batch_size)
        if len(ordered[i : i + global_batch_size]) == global_batch_size
    ]
    if not batches and ordered:
        batches = [ordered]
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------------------
# Model loading (supports HF model ID/folder OR Optimus .pt checkpoint)
# ---------------------------------------------------------------------------

def load_base_model_and_tokenizer(
    base_model: str,
    torch_dtype: torch.dtype,
    device: torch.device,
) -> Tuple[Any, Any]:
    """Load LlamaForCausalLM + GPT-2 tokenizer with Optimus chat template."""
    from transformers import AutoTokenizer, LlamaForCausalLM

    base_path = Path(base_model)
    if base_path.exists() and base_path.is_file() and base_path.suffix == ".pt":
        from eval import build_hf_llama_config, load_optimus_from_checkpoint, optimus_to_hf_state_dict

        print(f"[sft] Converting raw Optimus checkpoint {base_path} to Hugging Face LlamaForCausalLM...")
        opt_model, opt_cfg, ckpt_meta = load_optimus_from_checkpoint(base_path, device="cpu")
        hf_cfg = build_hf_llama_config(opt_cfg, export_dtype=torch_dtype)
        hf_model = LlamaForCausalLM(hf_cfg)
        hf_sd = optimus_to_hf_state_dict(opt_model, target_dtype=torch_dtype)
        hf_model.load_state_dict(hf_sd, strict=True)
        hf_model.tie_weights()
        tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
        print(
            f"[sft] Loaded checkpoint step={ckpt_meta.get('global_step', '?')} "
            f"tokens={ckpt_meta.get('tokens_processed', '?'):,}"
        )
    else:
        print(f"[sft] Loading Hugging Face model & tokenizer from {base_model}...")
        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        hf_model = LlamaForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype)
        if hf_model.config.tie_word_embeddings:
            hf_model.tie_weights()

    if tokenizer.eos_token is None:
        raise RuntimeError("Tokenizer must define eos_token!")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = OPTIMUS_CHAT_TEMPLATE

    hf_model.config.pad_token_id = int(tokenizer.pad_token_id)
    hf_model.config.eos_token_id = int(tokenizer.eos_token_id)
    if getattr(hf_model, "generation_config", None) is not None:
        hf_model.generation_config.pad_token_id = int(tokenizer.pad_token_id)
        hf_model.generation_config.eos_token_id = int(tokenizer.eos_token_id)

    hf_model.to(device=device, dtype=torch_dtype)
    if hf_model.config.tie_word_embeddings:
        hf_model.tie_weights()
        assert hf_model.lm_head.weight.data_ptr() == hf_model.model.embed_tokens.weight.data_ptr(), (
            "Tied embedding weights became untied after device move!"
        )
    return hf_model, tokenizer


def configure_sft_optimizer(
    model: torch.nn.Module,
    cfg: SFTConfig,
    device_type: str,
) -> Tuple[torch.optim.AdamW, bool]:
    """Configure AdamW with weight decay strictly on unique 2D+ matrices."""
    import inspect

    decay_params: List[torch.nn.Parameter] = []
    nodecay_params: List[torch.nn.Parameter] = []
    seen_ptrs = set()

    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        ptr = p.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    fused_avail = "fused" in inspect.signature(torch.optim.AdamW).parameters
    fused = bool(cfg.use_fused_adamw and fused_avail and device_type == "cuda")
    kwargs = {"fused": True} if fused else {}
    opt = torch.optim.AdamW(
        groups,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.adam_eps,
        **kwargs,
    )
    return opt, fused


def _get_cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return min_lr
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(max(float(step - warmup_steps) / float(decay_steps), 0.0), 1.0)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (peak_lr - min_lr)


# ---------------------------------------------------------------------------
# Evaluation, chat generation, and HF Instruct export
# ---------------------------------------------------------------------------

def _token_sum_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Exact sum of cross-entropy losses across active (non -100) shifted tokens."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    )


@torch.no_grad()
def evaluate_sft_loss(
    model: torch.nn.Module,
    val_examples: List[Dict[str, List[int]]],
    pad_token_id: int,
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
) -> Tuple[float, int]:
    """Compute exact token-weighted validation loss over held-out SFT responses."""
    if not val_examples:
        return float("nan"), 0
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_active_tokens = 0
    try:
        for i in range(0, len(val_examples), batch_size):
            chunk = val_examples[i : i + batch_size]
            input_ids, attn_mask, labels, active_toks = _collate_sft_batch(
                chunk, pad_token_id=pad_token_id, pad_multiple=8, max_seq_len=max_seq_len
            )
            if active_toks == 0:
                continue
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            labels = labels.to(device)
            outputs = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            loss_sum = _token_sum_ce_loss(outputs.logits, labels)
            total_loss_sum += float(loss_sum.item())
            total_active_tokens += active_toks
    finally:
        if was_training:
            model.train()

    if total_active_tokens == 0:
        return float("nan"), 0
    return total_loss_sum / float(total_active_tokens), total_active_tokens


@torch.no_grad()
def generate_instruct_samples(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[List[Dict[str, str]]],
    device: torch.device,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.12,
) -> List[Dict[str, str]]:
    """Generate responses using tokenizer.apply_chat_template."""
    was_training = model.training
    model.eval()
    results: List[Dict[str, str]] = []
    try:
        for idx, messages in enumerate(prompts, start=1):
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            enc = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(device)
            prompt_len = int(enc["input_ids"].shape[1])

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "eos_token_id": int(tokenizer.eos_token_id),
                "pad_token_id": int(tokenizer.pad_token_id),
                "repetition_penalty": repetition_penalty,
            }
            if temperature > 0.0:
                gen_kwargs.update(
                    {
                        "do_sample": True,
                        "temperature": temperature,
                        "top_k": top_k,
                        "top_p": top_p,
                    }
                )
            else:
                gen_kwargs["do_sample"] = False

            out_ids = model.generate(**enc, **gen_kwargs)
            new_tokens = out_ids[0, prompt_len:].tolist()
            if int(tokenizer.eos_token_id) in new_tokens:
                new_tokens = new_tokens[: new_tokens.index(int(tokenizer.eos_token_id))]
            response_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            user_prompt = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            results.append(
                {
                    "index": str(idx),
                    "prompt": user_prompt,
                    "rendered_prompt": rendered,
                    "response": response_text,
                    "generated_tokens": str(len(new_tokens)),
                }
            )
    finally:
        if was_training:
            model.train()
    return results


def save_hf_instruct_export(
    model: Any,
    tokenizer: Any,
    export_dir: Path,
    export_dtype_str: str = "bfloat16",
    verify_reload: bool = True,
) -> Dict[str, Any]:
    """Save HF LlamaForCausalLM + tokenizer with chat_template and verify reload."""
    from transformers import AutoTokenizer, LlamaForCausalLM

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    target_dtype = dtype_map[export_dtype_str]
    export_dir.mkdir(parents=True, exist_ok=True)

    orig_dtype = next(model.parameters()).dtype
    orig_device = next(model.parameters()).device

    model_cpu = model.to(device="cpu", dtype=target_dtype)
    if model_cpu.config.tie_word_embeddings:
        model_cpu.tie_weights()
    model_cpu.save_pretrained(export_dir, safe_serialization=True)
    tokenizer.save_pretrained(export_dir)

    # Restore model back to training device/dtype if training continues.
    model.to(device=orig_device, dtype=orig_dtype)
    if model.config.tie_word_embeddings:
        model.tie_weights()

    reload_ok = False
    chat_template_ok = False
    num_params = int(sum(p.numel() for p in model_cpu.parameters()))
    if verify_reload:
        reloaded = LlamaForCausalLM.from_pretrained(export_dir, torch_dtype=target_dtype)
        reloaded_tok = AutoTokenizer.from_pretrained(export_dir, use_fast=True)
        test_rendered = reloaded_tok.apply_chat_template(
            [{"role": "user", "content": "Hello"}], tokenize=False, add_generation_prompt=True
        )
        chat_template_ok = "### User:" in test_rendered and "### Assistant:" in test_rendered
        enc = reloaded_tok(test_rendered, return_tensors="pt")
        with torch.no_grad():
            logits = reloaded(**enc).logits
        reload_ok = logits.shape[-1] == model_cpu.config.vocab_size
        num_params = int(sum(p.numel() for p in reloaded.parameters()))

    return {
        "export_dir": str(export_dir),
        "export_dtype": export_dtype_str,
        "num_parameters": num_params,
        "reload_verified": reload_ok,
        "chat_template_verified": chat_template_ok,
    }


# ---------------------------------------------------------------------------
# Main SFT training engine
# ---------------------------------------------------------------------------

def run_sft(
    cfg: SFTConfig,
    on_commit: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Run Supervised Fine-Tuning on Optimus and export Instruct weights."""
    t_start = time.time()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        device = torch.device("cuda")
        dtype_map = {
            "bfloat16": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        train_dtype = dtype_map[cfg.dtype]
    else:
        device = torch.device("cpu")
        train_dtype = torch.float32 if cfg.dtype != "bfloat16" else torch.bfloat16

    out_dir = Path(cfg.output_dir)
    ckpt_dir = Path(cfg.checkpoint_dir)
    export_dir = Path(cfg.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_base_model_and_tokenizer(
        cfg.base_model, torch_dtype=train_dtype, device=device
    )
    data_stats: Dict[str, Any] = {}
    train_examples, val_examples = load_sft_splits(cfg, tokenizer=tokenizer, stats_out=data_stats)

    steps_per_epoch = max(1, math.ceil(len(train_examples) / max(cfg.global_batch_size, 1)))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else (cfg.epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(total_steps * cfg.warmup_ratio)))

    optimizer, fused_enabled = configure_sft_optimizer(model, cfg, device_type=device.type)

    print("=" * 72)
    print(f"OPTIMUS SFT (INSTRUCT TUNING) | base={cfg.base_model}")
    print(f"  Dataset              : {cfg.dataset_name} ({cfg.dataset_config or 'default'})")
    print(f"  Device / dtype       : {device} / {train_dtype} | fused_adamw={fused_enabled}")
    print(f"  Train / Val examples : {len(train_examples):,} / {len(val_examples):,}")
    print(f"  Batch (mbs x accum)  : {cfg.micro_batch_size} x {cfg.grad_accum_steps} = {cfg.global_batch_size}")
    print(f"  Epochs / total steps : {cfg.epochs} / {total_steps:,} (warmup={warmup_steps})")
    print(f"  LR peak -> min       : {cfg.learning_rate:.2e} -> {cfg.min_lr:.2e}")
    print(f"  Export dir           : {export_dir}")
    print("=" * 72)

    # Baseline SFT validation loss before updating weights.
    base_val_loss, val_sup_tokens = evaluate_sft_loss(
        model,
        val_examples,
        pad_token_id=int(tokenizer.pad_token_id),
        batch_size=cfg.micro_batch_size,
        max_seq_len=cfg.max_seq_len,
        device=device,
    )
    best_val_loss = base_val_loss
    print(
        f"[sft-val step     0] baseline_val_loss={base_val_loss:.4f} | "
        f"ppl={math.exp(min(base_val_loss, 20.0)):.2f} | val_sup_tokens={val_sup_tokens:,}"
    )

    metrics_path = out_dir / "sft_metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    best_export_dir = ckpt_dir / "best_hf"

    global_step = 0
    tokens_seen_total = 0
    tokens_supervised = 0
    last_billing_ts = time.time()
    cumulative_cost_usd = 0.0
    last_train_loss = float("nan")
    last_val_loss = base_val_loss

    model.train()
    stop_training = False
    for epoch in range(cfg.epochs):
        if stop_training:
            break
        epoch_batches = _build_epoch_batches(
            train_examples, cfg.global_batch_size, seed=cfg.seed, epoch=epoch
        )
        for batch_items in epoch_batches:
            if global_step >= total_steps:
                stop_training = True
                break

            lr = _get_cosine_lr(
                global_step, total_steps, warmup_steps, cfg.learning_rate, cfg.min_lr
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Split global batch into microbatches and count total active supervised tokens
            # beforehand so gradient accumulation matches exact token-level CE loss.
            microbatches = [
                _collate_sft_batch(
                    batch_items[i : i + cfg.micro_batch_size],
                    pad_token_id=int(tokenizer.pad_token_id),
                    pad_multiple=8,
                    max_seq_len=cfg.max_seq_len,
                )
                for i in range(0, len(batch_items), cfg.micro_batch_size)
            ]
            step_active_tokens = sum(mb[3] for mb in microbatches)
            if step_active_tokens == 0:
                continue

            optimizer.zero_grad(set_to_none=True)
            step_loss_sum_gpu = torch.zeros((), device=device, dtype=torch.float32)

            for input_ids, attn_mask, labels, _ in microbatches:
                input_ids = input_ids.to(device, non_blocking=(device.type == "cuda"))
                attn_mask = attn_mask.to(device, non_blocking=(device.type == "cuda"))
                labels = labels.to(device, non_blocking=(device.type == "cuda"))

                outputs = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                loss_sum = _token_sum_ce_loss(outputs.logits, labels)
                normalized_loss = loss_sum / float(step_active_tokens)
                normalized_loss.backward()

                step_loss_sum_gpu = step_loss_sum_gpu + loss_sum.detach().to(torch.float32)
                tokens_seen_total += int(attn_mask.sum().item())

            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            now = time.time()
            cumulative_cost_usd += (now - last_billing_ts) * cfg.container_cost_per_sec
            last_billing_ts = now
            global_step += 1
            tokens_supervised += step_active_tokens

            if global_step == 1 or global_step % cfg.log_interval == 0 or global_step == total_steps:
                step_loss = float(step_loss_sum_gpu.item()) / float(step_active_tokens)
                grad_norm = float(grad_norm_t.item())
                if not math.isfinite(step_loss):
                    raise RuntimeError(f"Non-finite SFT loss ({step_loss}) at step {global_step}!")
                last_train_loss = step_loss
                print(
                    f"[sft step {global_step:>4d}/{total_steps}] "
                    f"ep={epoch + 1}/{cfg.epochs} | loss={step_loss:.4f} | lr={lr:.2e} | "
                    f"gnorm={grad_norm:.3f} | sup_tok={tokens_supervised:,} | cost=${cumulative_cost_usd:.3f}"
                )
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "event": "sft_train",
                                "step": global_step,
                                "epoch": epoch + 1,
                                "loss": step_loss,
                                "lr": lr,
                                "grad_norm": grad_norm,
                                "tokens_supervised": tokens_supervised,
                                "tokens_seen_total": tokens_seen_total,
                                "estimated_cost_usd": cumulative_cost_usd,
                            }
                        )
                        + "\n"
                    )

            is_eval_step = (
                (cfg.val_interval > 0 and global_step % cfg.val_interval == 0)
                or global_step == total_steps
            )
            if is_eval_step and val_examples:
                val_loss, _ = evaluate_sft_loss(
                    model,
                    val_examples,
                    pad_token_id=int(tokenizer.pad_token_id),
                    batch_size=cfg.micro_batch_size,
                    max_seq_len=cfg.max_seq_len,
                    device=device,
                )
                last_val_loss = val_loss
                is_best = math.isfinite(val_loss) and val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                    save_hf_instruct_export(
                        model, tokenizer, best_export_dir, export_dtype_str=cfg.export_dtype, verify_reload=False
                    )
                    if on_commit is not None:
                        on_commit()
                print(
                    f"[sft-val {global_step:>4d}/{total_steps}] "
                    f"val_loss={val_loss:.4f} | ppl={math.exp(min(val_loss, 20.0)):.2f} | "
                    f"best={best_val_loss:.4f}{' *NEW BEST*' if is_best else ''}"
                )
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "event": "sft_val",
                                "step": global_step,
                                "val_loss": val_loss,
                                "val_ppl": math.exp(min(val_loss, 20.0)),
                                "best_val_loss": best_val_loss,
                            }
                        )
                        + "\n"
                    )

    # Export final HF model (if best_hf exists and improved over baseline, export final or best).
    # Note: in SFT, final checkpoint often performs best qualitatively, while best_hf is also saved.
    # Save final weights directly to `export_dir` AND keep `best_hf` in `ckpt_dir` for comparison.
    export_report = save_hf_instruct_export(
        model,
        tokenizer,
        export_dir=export_dir,
        export_dtype_str=cfg.export_dtype,
        verify_reload=True,
    )

    samples = generate_instruct_samples(
        model=model,
        tokenizer=tokenizer,
        prompts=DEFAULT_INSTRUCT_PROMPTS,
        device=device,
        max_new_tokens=160,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.12,
    )
    samples_path = out_dir / "sft_samples.txt"
    with open(samples_path, "w", encoding="utf-8") as sf:
        sf.write(f"Optimus-200M-Instruct Evaluation Samples (base: {cfg.base_model})\n")
        sf.write(
            f"dataset={cfg.dataset_name} ({cfg.dataset_config}) | "
            f"steps={global_step} | val_loss={last_val_loss:.4f} (baseline={base_val_loss:.4f})\n"
        )
        sf.write("=" * 80 + "\n\n")
        for item in samples:
            sf.write(f"[Prompt {item['index']}] (+{item['generated_tokens']} tok)\n")
            sf.write(f"User: {item['prompt']}\n")
            sf.write(f"Assistant: {item['response']}\n")
            sf.write("-" * 80 + "\n\n")

    summary: Dict[str, Any] = {
        "status": "completed",
        "base_model": cfg.base_model,
        "dataset_name": cfg.dataset_name,
        "dataset_config": cfg.dataset_config,
        **data_stats,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "global_step": global_step,
        "total_steps": total_steps,
        "tokens_seen_total": tokens_seen_total,
        "tokens_supervised": tokens_supervised,
        "baseline_val_loss": base_val_loss,
        "final_train_loss": last_train_loss,
        "final_val_loss": last_val_loss,
        "best_val_loss": best_val_loss,
        "final_val_ppl": math.exp(min(last_val_loss, 20.0)) if math.isfinite(last_val_loss) else None,
        "elapsed_seconds": time.time() - t_start,
        "estimated_cost_usd": cumulative_cost_usd,
        "samples_file": str(samples_path),
        "best_hf_dir": str(best_export_dir) if best_export_dir.exists() else None,
        "hf_export": export_report,
    }
    report_path = out_dir / "sft_report.json"
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(summary, rf, indent=2)

    if on_commit is not None:
        on_commit()

    print(f"[sft] Completed in {summary['elapsed_seconds']:.1f}s | Exported to {export_dir}")
    print(f"[sft] Samples saved to {samples_path} | Report saved to {report_path}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Supervised Fine-Tuning (Instruct) for Optimus-200M")
    p.add_argument("--base-model", type=str, default="SeifElden2342532/optimus-200m")
    p.add_argument("--dataset", type=str, default="HuggingFaceTB/smoltalk")
    p.add_argument("--dataset-config", type=str, default="all")
    p.add_argument("--dataset-split", type=str, default="train")
    p.add_argument("--local-path", type=str, default=None)
    p.add_argument("--max-samples", type=int, default=50_000)
    p.add_argument("--val-samples", type=int, default=1_000)
    p.add_argument("--max-seq-len", type=int, default=2_048)
    p.add_argument("--no-everyday", action="store_true", help="Disable mixing everyday-conversations")
    p.add_argument("--everyday-repeat", type=int, default=3, help="Upsample factor for everyday-conversations")
    p.add_argument("--everyday-local-path", type=str, default=None)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=3e-5)
    p.add_argument("--min-lr", type=float, default=3e-6)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--no-fused", action="store_true")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--val-interval", type=int, default=200)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints/sft")
    p.add_argument("--output-dir", type=str, default="outputs/sft")
    p.add_argument("--export-dir", type=str, default="outputs/hf_optimus_200m_instruct")
    p.add_argument("--export-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    ds_cfg = None if (args.dataset_config or "").lower() in {"", "none"} else args.dataset_config
    if args.dataset == "yahma/alpaca-cleaned" and args.dataset_config == "all":
        ds_cfg = None

    cfg = SFTConfig(
        base_model=args.base_model,
        dataset_name=args.dataset,
        dataset_config=ds_cfg,
        dataset_split=args.dataset_split,
        local_path=args.local_path,
        max_samples=args.max_samples,
        val_samples=args.val_samples,
        max_seq_len=args.max_seq_len,
        include_everyday=not args.no_everyday,
        everyday_repeat=args.everyday_repeat,
        everyday_local_path=args.everyday_local_path,
        epochs=args.epochs,
        max_steps=args.max_steps,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        min_lr=args.min_lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        dtype=args.dtype,
        use_fused_adamw=not args.no_fused,
        log_interval=args.log_interval,
        val_interval=args.val_interval,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        export_dir=args.export_dir,
        export_dtype=args.export_dtype,
        seed=args.seed,
    )
    summary = run_sft(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
