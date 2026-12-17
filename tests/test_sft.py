"""Unit and integration tests for Optimus SFT (Instruct tuning)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import OptimusConfig
from eval import export_to_huggingface
from model import OptimusModel
from sft import (
    OPTIMUS_CHAT_TEMPLATE,
    SFTConfig,
    _collate_sft_batch,
    _should_mix_everyday,
    encode_messages_for_sft,
    extract_messages,
    load_sft_splits,
    run_sft,
)


def _get_test_tokenizer():
    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    tok.pad_token = tok.eos_token
    tok.chat_template = OPTIMUS_CHAT_TEMPLATE
    return tok


def test_extract_messages_schemas_and_eos_sanitization():
    # SmolTalk messages schema
    smol = {
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Hi <|endoftext|> there"},
            {"role": "assistant", "content": "Hello!"},
        ]
    }
    parsed = extract_messages(smol)
    assert parsed is not None
    assert [m["role"] for m in parsed] == ["system", "user", "assistant"]
    assert "<|endoftext|>" not in parsed[1]["content"]

    # Alpaca schema
    alp = {"instruction": "Add 2+2.", "input": "", "output": "4"}
    parsed_alp = extract_messages(alp)
    assert parsed_alp == [
        {"role": "user", "content": "Add 2+2."},
        {"role": "assistant", "content": "4"},
    ]

    # ShareGPT schema
    sg = {
        "conversations": [
            {"from": "human", "value": "Capital of Egypt?"},
            {"from": "gpt", "value": "Cairo."},
        ]
    }
    parsed_sg = extract_messages(sg)
    assert parsed_sg == [
        {"role": "user", "content": "Capital of Egypt?"},
        {"role": "assistant", "content": "Cairo."},
    ]


def test_encode_messages_matches_chat_template_and_masks_prompts():
    tok = _get_test_tokenizer()
    msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Capital of Egypt?"},
        {"role": "assistant", "content": "Cairo."},
        {"role": "user", "content": "River?"},
        {"role": "assistant", "content": "The Nile."},
    ]
    encoded = encode_messages_for_sft(msgs, tokenizer=tok, max_seq_len=512)
    assert encoded is not None

    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    expected_ids = tok(rendered, add_special_tokens=False)["input_ids"]
    assert encoded["input_ids"] == expected_ids

    # Check exact prompt vs assistant masking
    eos_id = tok.eos_token_id
    pairs = list(zip(encoded["input_ids"], encoded["labels"]))
    supervised_tokens = [tid for tid, lbl in pairs if lbl != -100]
    assert supervised_tokens.count(eos_id) == 2
    decoded_supervised = tok.decode(supervised_tokens, skip_special_tokens=False)
    assert decoded_supervised == "Cairo.<|endoftext|>The Nile.<|endoftext|>"


def test_collate_sft_batch_padding_and_masks():
    tok = _get_test_tokenizer()
    ex1 = encode_messages_for_sft(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        tok,
        max_seq_len=128,
    )
    ex2 = encode_messages_for_sft(
        [{"role": "user", "content": "Explain gravity briefly."}, {"role": "assistant", "content": "Gravity attracts mass."}],
        tok,
        max_seq_len=128,
    )
    assert ex1 is not None and ex2 is not None
    input_ids, attn_mask, labels, active = _collate_sft_batch(
        [ex1, ex2], pad_token_id=tok.eos_token_id, pad_multiple=8, max_seq_len=128
    )
    assert input_ids.shape[0] == 2
    assert input_ids.shape[1] % 8 == 0
    assert active > 0
    # Padding positions must have attn_mask=0 and labels=-100
    pad_positions = attn_mask == 0
    assert bool((labels[pad_positions] == -100).all())


def test_end_to_end_sft_from_hf_export(tmp_path: Path):
    # 1. Create a tiny Optimus model and export it to HF format (simulating SeifElden2342532/optimus-200m)
    tiny_cfg = OptimusConfig(
        model_name="Optimus-TinySFT",
        vocab_size=50_257,
        max_seq_len=128,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        intermediate_size=192,
    )
    tiny_model = OptimusModel(tiny_cfg)
    base_hf_dir = tmp_path / "base_hf"
    export_to_huggingface(
        optimus_model=tiny_model,
        export_dir=base_hf_dir,
        export_dtype_str="float32",
        verify_logits=False,
    )

    # 2. Create synthetic local SFT JSONL dataset
    sft_jsonl = tmp_path / "train_sft.jsonl"
    records = []
    for i in range(24):
        records.append(
            {
                "messages": [
                    {"role": "user", "content": f"Question {i}: What is the capital of Egypt?"},
                    {"role": "assistant", "content": "The capital of Egypt is Cairo."},
                ]
            }
        )
    sft_jsonl.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    # 3. Run SFT locally on CPU
    sft_cfg = SFTConfig(
        base_model=str(base_hf_dir),
        dataset_name="local",
        local_path=str(sft_jsonl),
        max_samples=20,
        val_samples=4,
        max_seq_len=128,
        epochs=1,
        max_steps=3,
        micro_batch_size=2,
        grad_accum_steps=2,
        learning_rate=5e-4,
        min_lr=1e-4,
        dtype="float32",
        use_fused_adamw=False,
        log_interval=1,
        val_interval=2,
        checkpoint_dir=str(tmp_path / "ckpt_sft"),
        output_dir=str(tmp_path / "out_sft"),
        export_dir=str(tmp_path / "instruct_hf"),
        export_dtype="float32",
    )
    report = run_sft(sft_cfg)
    assert report["status"] == "completed"
    assert report["global_step"] == 3
    assert report["tokens_supervised"] > 0
    assert Path(report["samples_file"]).exists()
    assert report["hf_export"]["reload_verified"] is True
    assert report["hf_export"]["chat_template_verified"] is True
    assert report["hf_export"]["num_parameters"] == tiny_cfg.parameter_breakdown()["total"]


def test_everyday_mixing_rules_and_zero_leakage(tmp_path: Path):
    # Default HF smoltalk("all") mixes everyday-conversations; local-only does not
    assert _should_mix_everyday(SFTConfig()) is True
    assert _should_mix_everyday(SFTConfig(include_everyday=False)) is False
    assert _should_mix_everyday(SFTConfig(dataset_name="local", local_path="dummy.jsonl")) is False
    assert _should_mix_everyday(SFTConfig(dataset_config="everyday-conversations")) is False

    tok = _get_test_tokenizer()
    primary_jsonl = tmp_path / "primary.jsonl"
    everyday_jsonl = tmp_path / "everyday.jsonl"

    primary_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Primary task {i}"},
                {"role": "assistant", "content": f"Primary answer {i}."},
            ]
        }
        for i in range(100)
    ]
    everyday_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Hi, everyday chat {i}!"},
                {"role": "assistant", "content": f"Hello back {i}!"},
            ]
        }
        for i in range(10)
    ]
    primary_jsonl.write_text("\n".join(json.dumps(r) for r in primary_rows), encoding="utf-8")
    everyday_jsonl.write_text("\n".join(json.dumps(r) for r in everyday_rows), encoding="utf-8")

    cfg = SFTConfig(
        dataset_name="local",
        local_path=str(primary_jsonl),
        everyday_local_path=str(everyday_jsonl),
        include_everyday=True,
        everyday_repeat=3,
        everyday_val_ratio=0.20,  # 2 everyday val, 8 everyday train * 3 = 24
        max_samples=80,
        val_samples=8,
        max_seq_len=128,
    )
    stats = {}
    train_ex, val_ex = load_sft_splits(cfg, tokenizer=tok, stats_out=stats)
    assert stats["include_everyday"] is True
    assert stats["everyday_val"] == 2
    assert stats["everyday_train_unique"] == 8
    assert stats["everyday_train_repeated"] == 24
    assert len(train_ex) == 80
    assert len(val_ex) == 8

    # Crucial: zero overlap between train and val conversations even after upsampling!
    train_texts = {tok.decode(ex["input_ids"]) for ex in train_ex}
    val_texts = {tok.decode(ex["input_ids"]) for ex in val_ex}
    assert train_texts.isdisjoint(val_texts)


def test_modal_app_has_sft_without_breaking_pretrain():
    import modal_app

    assert modal_app.prepare_data_remote is not None
    assert modal_app.train_remote is not None
    assert modal_app.evaluate_remote is not None
    assert modal_app.sft_remote is not None
