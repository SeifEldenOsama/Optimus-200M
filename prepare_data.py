"""Streaming FineWeb-Edu dataset preparation and memmap shard loader for Optimus.

Features:
- Streams HuggingFaceFW/fineweb-edu (config: sample-10BT) without downloading
  the full corpus to disk or RAM.
- GPT-2 BPE tokenizer (vocab_size=50,257, EOS=<|endoftext|>=50,256), using
  tiktoken (fast Rust batch encoder) with optional Hugging Face fallback.
- Safe handling of literal special-token strings inside raw web text via
  encode_ordinary_batch + explicit EOS append between documents.
- Deterministic hash-based document-level train/val split (zero leakage).
- Exact token targets: 4,000,000,000 train + 50,000,000 val = 4,050,000,000 total.
- Sequential uint16 binary shards with atomic writes, SHA-256 checksums,
  progress.json resumption cursor, and transient stream error recovery.
- ShardedTokenDataset: np.memmap virtual concatenation loader (never loads all
  shards into RAM) with deterministic validation iteration and resumable RNG.

Examples:
    # Full 4B train / 50M val preparation (writes to /data on Modal or ./data locally)
    python prepare_data.py --data-dir data

    # Small streaming subset for dry-run testing
    python prepare_data.py --data-dir data/dry_run --train-tokens 5242880 --val-tokens 524288

    # Verify shard integrity and token counts
    python prepare_data.py --data-dir data --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from config import DataConfig


# ---------------------------------------------------------------------------
# Tokenizer abstraction (GPT-2 BPE, vocab_size=50,257, EOS=50,256)
# ---------------------------------------------------------------------------

class GPT2TokenizerAdapter:
    """Unified GPT-2 BPE encoder backed by tiktoken (default) or transformers."""

    def __init__(self, backend: str = "auto", num_threads: int = 8) -> None:
        self.vocab_size = 50_257
        self.eos_token_id = 50_256
        self.num_threads = max(1, num_threads)
        self.backend = backend

        if backend == "auto":
            try:
                import tiktoken  # noqa: F401
                self.backend = "tiktoken"
            except ImportError:
                self.backend = "hf"

        if self.backend == "tiktoken":
            import tiktoken
            self._enc = tiktoken.get_encoding("gpt2")
            if self._enc.n_vocab != self.vocab_size:
                raise RuntimeError(
                    f"Unexpected tiktoken gpt2 vocab_size={self._enc.n_vocab}, expected {self.vocab_size}"
                )
            if self._enc.eot_token != self.eos_token_id:
                raise RuntimeError(
                    f"Unexpected tiktoken gpt2 eot_token={self._enc.eot_token}, expected {self.eos_token_id}"
                )
        elif self.backend == "hf":
            from transformers import AutoTokenizer
            self._enc = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
            if len(self._enc) != self.vocab_size:
                raise RuntimeError(
                    f"Unexpected HF gpt2 vocab_size={len(self._enc)}, expected {self.vocab_size}"
                )
            if self._enc.eos_token_id != self.eos_token_id:
                raise RuntimeError(
                    f"Unexpected HF gpt2 eos_token_id={self._enc.eos_token_id}, expected {self.eos_token_id}"
                )
        else:
            raise ValueError(f"Unknown tokenizer backend {backend!r}; expected auto|tiktoken|hf")

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        """Encode plain document strings ignoring embedded special-token literals."""
        if not texts:
            return []
        if self.backend == "tiktoken":
            return self._enc.encode_ordinary_batch(texts, num_threads=self.num_threads)
        # HF GPT-2 tokenizer: encode without adding BOS/EOS; we append EOS explicitly.
        out = self._enc(texts, add_special_tokens=False, truncation=False, verbose=False)
        return out["input_ids"]

    def decode(self, token_ids: List[int]) -> str:
        return self._enc.decode(token_ids)


# ---------------------------------------------------------------------------
# Text validation, cleaning, and deterministic document-level splitting
# ---------------------------------------------------------------------------

_WHITESPACE_ONLY_RE = re.compile(r"^\s*$")


def clean_and_validate_text(
    text: Any,
    min_chars: int = 10,
    max_chars: int = 2_000_000,
) -> Optional[str]:
    """Validate and normalize a raw document string; return None if rejected."""
    if not isinstance(text, str):
        return None
    if "\x00" in text:
        text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    length = len(text)
    if length < min_chars or length > max_chars:
        return None
    if _WHITESPACE_ONLY_RE.match(text):
        return None
    return text


def assign_document_split(
    doc_key: str,
    val_bucket_mod: int = 10_000,
    val_bucket_threshold: int = 150,
    salt: str = "optimus-v1-doc-split",
) -> str:
    """Deterministically route a document ID (or text hash) to 'val' or 'train'.

    Using a cryptographic hash prevents document leakage across restarts and
    ensures validation samples come uniformly across all Common Crawl dumps.
    """
    digest = hashlib.blake2b(f"{salt}:{doc_key}".encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, byteorder="big") % val_bucket_mod
    return "val" if bucket < val_bucket_threshold else "train"


def document_key_from_example(example: Dict[str, Any], cleaned_text: str) -> str:
    """Build a stable document identifier for leak-free splitting."""
    raw_id = example.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()
    # Fallback: hash normalized content if dataset lacks an explicit id field.
    return hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Atomic binary shard writer & JSON helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _write_shard_atomic(
    split_dir: Path,
    shard_index: int,
    tokens: np.ndarray,
    count: int,
) -> Dict[str, Any]:
    """Atomically write `tokens[:count]` (uint16) to a sequential .bin shard."""
    split_dir.mkdir(parents=True, exist_ok=True)
    filename = f"shard_{shard_index:05d}.bin"
    final_path = split_dir / filename
    tmp_path = split_dir / f"{filename}.tmp"

    view = np.ascontiguousarray(tokens[:count], dtype=np.uint16)
    with open(tmp_path, "wb") as f:
        f.write(view.tobytes())
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_path, final_path)
    byte_size = final_path.stat().st_size
    expected_bytes = count * 2
    if byte_size != expected_bytes:
        raise RuntimeError(
            f"Shard byte mismatch for {final_path}: got {byte_size}, expected {expected_bytes}"
        )
    checksum = _sha256_file(final_path)
    return {
        "index": shard_index,
        "path": f"{split_dir.name}/{filename}",
        "tokens": int(count),
        "bytes": int(byte_size),
        "sha256": checksum,
    }


def _cleanup_temp_files(data_dir: Path) -> int:
    removed = 0
    for pattern in ("*.tmp", "*/*.tmp"):
        for tmp_file in data_dir.glob(pattern):
            try:
                tmp_file.unlink()
                removed += 1
            except OSError:
                pass
    return removed


class _ShardBuffer:
    """Fixed-size uint16 RAM buffer for a single active shard."""

    def __init__(self, split: str, split_dir: Path, shard_capacity: int, start_shard_idx: int) -> None:
        self.split = split
        self.split_dir = split_dir
        self.shard_capacity = shard_capacity
        self.shard_idx = start_shard_idx
        self.buf = np.empty(shard_capacity, dtype=np.uint16)
        self.pos = 0
        self.total_written_to_disk = 0
        self.completed_shards: List[Dict[str, Any]] = []

    def pending_tokens(self) -> int:
        return self.pos

    def total_tokens(self) -> int:
        return self.total_written_to_disk + self.pos

    def append_tokens(
        self,
        token_ids: np.ndarray,
        on_shard_written: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> int:
        """Append uint16 tokens, flushing completed shards to disk as they fill."""
        offset = 0
        n = len(token_ids)
        flushed = 0
        while offset < n:
            space = self.shard_capacity - self.pos
            take = min(space, n - offset)
            self.buf[self.pos : self.pos + take] = token_ids[offset : offset + take]
            self.pos += take
            offset += take
            if self.pos == self.shard_capacity:
                meta = self.flush(on_shard_written=on_shard_written)
                if meta is not None:
                    flushed += 1
        return flushed

    def flush(
        self,
        on_shard_written: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Optional[Dict[str, Any]]:
        if self.pos == 0:
            return None
        meta = _write_shard_atomic(self.split_dir, self.shard_idx, self.buf, self.pos)
        self.completed_shards.append(meta)
        self.total_written_to_disk += self.pos
        self.shard_idx += 1
        self.pos = 0
        if on_shard_written is not None:
            on_shard_written(meta)
        return meta


# ---------------------------------------------------------------------------
# Document sources: HF streaming (production), local JSONL/txt, synthetic (tests)
# ---------------------------------------------------------------------------

def _iter_hf_documents(
    dataset_name: str,
    dataset_config: str,
    split: str,
    skip_docs: int,
) -> Iterator[Dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(
        dataset_name,
        name=dataset_config,
        split=split,
        streaming=True,
    )
    if skip_docs > 0:
        ds = ds.skip(skip_docs)
    for example in ds:
        yield example


def _iter_local_documents(local_path: Path, skip_docs: int) -> Iterator[Dict[str, Any]]:
    idx = 0
    if local_path.suffix == ".jsonl":
        with open(local_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                if idx < skip_docs:
                    idx += 1
                    continue
                idx += 1
                obj = json.loads(line)
                yield obj if isinstance(obj, dict) else {"text": str(obj), "id": f"local-{idx}"}
    else:
        with open(local_path, "r", encoding="utf-8") as f:
            raw = f.read()
        for para_idx, chunk in enumerate(raw.split("\n\n")):
            if idx < skip_docs:
                idx += 1
                continue
            idx += 1
            yield {"id": f"local-{para_idx}", "text": chunk}


def _iter_synthetic_documents(skip_docs: int, seed: int = 1337) -> Iterator[Dict[str, Any]]:
    """Deterministic English-like synthetic stream strictly for local unit tests."""
    vocab_words = [
        "the", "model", "learns", "language", "structure", "through", "self",
        "attention", "and", "feed", "forward", "networks", "operating", "on",
        "educational", "science", "mathematics", "history", "physics", "biology",
        "computing", "systems", "matrix", "multiplication", "gradients", "tokens",
        "predict", "next", "context", "window", "memory", "training", "validation",
        "entropy", "loss", "optimizer", "schedule", "cosine", "warmup", "layer",
    ]
    idx = skip_docs
    while True:
        rng = random.Random(seed + idx)
        length = rng.randint(80, 220)
        words = [rng.choice(vocab_words) for _ in range(length)]
        text = " ".join(words).capitalize() + "."
        yield {"id": f"synthetic-{idx}", "text": text}
        idx += 1


# ---------------------------------------------------------------------------
# Main dataset preparation routine (resumable, bounded RAM)
# ---------------------------------------------------------------------------

def _verify_existing_shards(data_dir: Path, shards: List[Dict[str, Any]], check_sha256: bool) -> int:
    total = 0
    for s in shards:
        p = data_dir / s["path"]
        if not p.exists():
            raise FileNotFoundError(f"Missing shard referenced in progress.json: {p}")
        expected_bytes = int(s["tokens"]) * 2
        actual_bytes = p.stat().st_size
        if actual_bytes != expected_bytes:
            raise RuntimeError(
                f"Corrupted shard size for {p}: actual={actual_bytes}, expected={expected_bytes}"
            )
        if check_sha256 and s.get("sha256"):
            actual_sha = _sha256_file(p)
            if actual_sha != s["sha256"]:
                raise RuntimeError(
                    f"SHA-256 mismatch for {p}: actual={actual_sha}, expected={s['sha256']}"
                )
        total += int(s["tokens"])
    return total


def prepare_dataset(
    cfg: DataConfig,
    source: str = "hf",
    local_input: Optional[str] = None,
    tokenizer_backend: str = "auto",
    num_threads: int = 8,
    encode_batch_size: int = 512,
    resume: bool = True,
    max_stream_retries: int = 10,
    on_commit: Optional[Callable[[], None]] = None,
    log_interval_sec: float = 30.0,
) -> Dict[str, Any]:
    """Stream, clean, tokenize, split, and write train/val uint16 shards."""
    data_dir = Path(cfg.data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = data_dir / "metadata.json"
    progress_path = data_dir / "progress.json"

    removed_tmp = _cleanup_temp_files(data_dir)
    if removed_tmp:
        print(f"[prepare_data] Removed {removed_tmp} leftover .tmp shard file(s).")

    # Check if already completed.
    if resume and metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            existing_meta = json.load(f)
        if (
            existing_meta.get("complete") is True
            and existing_meta.get("train_tokens") == cfg.target_train_tokens
            and existing_meta.get("val_tokens") == cfg.target_val_tokens
        ):
            print(
                f"[prepare_data] Dataset already complete in {data_dir} "
                f"(train={existing_meta['train_tokens']:,}, val={existing_meta['val_tokens']:,}). "
                "Running quick size verification..."
            )
            _verify_existing_shards(data_dir, existing_meta["train_shards"], check_sha256=False)
            _verify_existing_shards(data_dir, existing_meta["val_shards"], check_sha256=False)
            return existing_meta

    # Initialize or restore resumption state.
    train_shards: List[Dict[str, Any]] = []
    val_shards: List[Dict[str, Any]] = []
    docs_seen = 0
    docs_skipped_invalid = 0
    docs_skipped_full_split = 0
    docs_train = 0
    docs_val = 0
    committed_train_tokens = 0
    committed_val_tokens = 0

    if resume and progress_path.exists():
        with open(progress_path, "r", encoding="utf-8") as f:
            prog = json.load(f)
        if (
            prog.get("target_train_tokens") == cfg.target_train_tokens
            and prog.get("target_val_tokens") == cfg.target_val_tokens
            and prog.get("dataset_name") == cfg.dataset_name
            and prog.get("dataset_config") == cfg.dataset_config
            and prog.get("source") == source
        ):
            train_shards = list(prog.get("train_shards", []))
            val_shards = list(prog.get("val_shards", []))
            committed_train_tokens = _verify_existing_shards(data_dir, train_shards, check_sha256=False)
            committed_val_tokens = _verify_existing_shards(data_dir, val_shards, check_sha256=False)
            docs_seen = int(prog.get("docs_seen", 0))
            docs_skipped_invalid = int(prog.get("docs_skipped_invalid", 0))
            docs_skipped_full_split = int(prog.get("docs_skipped_full_split", 0))
            docs_train = int(prog.get("docs_train", 0))
            docs_val = int(prog.get("docs_val", 0))
            print(
                f"[prepare_data] Resuming from docs_seen={docs_seen:,}, "
                f"train={committed_train_tokens:,}/{cfg.target_train_tokens:,}, "
                f"val={committed_val_tokens:,}/{cfg.target_val_tokens:,}"
            )
        else:
            print(
                "[prepare_data] Existing progress.json targets/source differ from current config; "
                "starting fresh (remove old shards manually if reusing directory)."
            )

    tokenizer = GPT2TokenizerAdapter(backend=tokenizer_backend, num_threads=num_threads)
    print(
        f"[prepare_data] Tokenizer: GPT-2 BPE via {tokenizer.backend} "
        f"(vocab_size={tokenizer.vocab_size}, eos_id={tokenizer.eos_token_id}, threads={tokenizer.num_threads})"
    )
    print(
        f"[prepare_data] Source: {source} "
        f"({cfg.dataset_name} / {cfg.dataset_config} if hf) | "
        f"Target train={cfg.target_train_tokens:,}, val={cfg.target_val_tokens:,}, "
        f"total={cfg.total_target_tokens:,}"
    )

    train_buf = _ShardBuffer("train", train_dir, cfg.train_shard_tokens, start_shard_idx=len(train_shards))
    train_buf.completed_shards = train_shards
    train_buf.total_written_to_disk = committed_train_tokens

    val_buf = _ShardBuffer("val", val_dir, cfg.val_shard_tokens, start_shard_idx=len(val_shards))
    val_buf.completed_shards = val_shards
    val_buf.total_written_to_disk = committed_val_tokens

    def _save_progress(doc_cursor: int) -> None:
        # IMPORTANT: progress.json tracks strictly committed on-disk shards.
        # If the container dies mid-shard, resumption replays cleanly from the
        # last committed cursor with zero duplication.
        payload = {
            "complete": False,
            "source": source,
            "dataset_name": cfg.dataset_name,
            "dataset_config": cfg.dataset_config,
            "target_train_tokens": cfg.target_train_tokens,
            "target_val_tokens": cfg.target_val_tokens,
            "tokenizer_backend": tokenizer.backend,
            "vocab_size": tokenizer.vocab_size,
            "eos_token_id": tokenizer.eos_token_id,
            "docs_seen": doc_cursor,
            "docs_skipped_invalid": docs_skipped_invalid,
            "docs_skipped_full_split": docs_skipped_full_split,
            "docs_train": docs_train,
            "docs_val": docs_val,
            "train_tokens_committed": train_buf.total_written_to_disk,
            "val_tokens_committed": val_buf.total_written_to_disk,
            "train_shards": train_buf.completed_shards,
            "val_shards": val_buf.completed_shards,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _atomic_write_json(progress_path, payload)

    # Maintain a committed cursor tied strictly to flushed shards.
    # For single-pass streaming, we only advance committed_cursor when BOTH
    # buffers have zero pending tokens — OR flush the smaller buffer whenever a
    # shard commits! Flushing both buffers when either completes guarantees an
    # exact, leak-free, duplication-free cursor at every progress checkpoint.
    def _commit_checkpoint(cursor_docs: int) -> None:
        if train_buf.pending_tokens() > 0:
            train_buf.flush()
        if val_buf.pending_tokens() > 0:
            val_buf.flush()
        _save_progress(cursor_docs)
        if on_commit is not None:
            on_commit()

    def _build_stream(skip_n: int) -> Iterator[Dict[str, Any]]:
        if source == "hf":
            return _iter_hf_documents(cfg.dataset_name, cfg.dataset_config, cfg.dataset_split, skip_n)
        if source == "local":
            if not local_input:
                raise ValueError("--local-input is required when --source=local")
            return _iter_local_documents(Path(local_input), skip_n)
        if source == "synthetic":
            return _iter_synthetic_documents(skip_n)
        raise ValueError(f"Unknown --source {source!r}; expected hf|local|synthetic")

    def _flush_encoded_batch(
        pending_items: List[Tuple[str, str]],
        cursor_docs: int,
    ) -> bool:
        """Encode and route a batch of (split, cleaned_text). Returns True if both targets met."""
        nonlocal docs_train, docs_val, docs_skipped_full_split
        if not pending_items:
            return (
                train_buf.total_tokens() >= cfg.target_train_tokens
                and val_buf.total_tokens() >= cfg.target_val_tokens
            )

        texts = [item[1] for item in pending_items]
        encoded_batch = tokenizer.encode_batch(texts)

        shard_completed = False

        def _mark_completed(_meta: Dict[str, Any]) -> None:
            nonlocal shard_completed
            shard_completed = True

        for (split_name, _), token_ids in zip(pending_items, encoded_batch):
            if split_name == "train":
                remaining = cfg.target_train_tokens - train_buf.total_tokens()
                if remaining <= 0:
                    docs_skipped_full_split += 1
                    continue
                if len(token_ids) + 1 <= remaining:
                    doc_arr = np.empty(len(token_ids) + 1, dtype=np.uint16)
                    doc_arr[:-1] = token_ids
                    doc_arr[-1] = tokenizer.eos_token_id
                else:
                    # Truncate final document so train hits exact target and ends with EOS.
                    doc_arr = np.empty(remaining, dtype=np.uint16)
                    if remaining > 1:
                        doc_arr[:-1] = token_ids[: remaining - 1]
                    doc_arr[-1] = tokenizer.eos_token_id
                train_buf.append_tokens(doc_arr, on_shard_written=_mark_completed)
                docs_train += 1
            else:
                remaining = cfg.target_val_tokens - val_buf.total_tokens()
                if remaining <= 0:
                    docs_skipped_full_split += 1
                    continue
                if len(token_ids) + 1 <= remaining:
                    doc_arr = np.empty(len(token_ids) + 1, dtype=np.uint16)
                    doc_arr[:-1] = token_ids
                    doc_arr[-1] = tokenizer.eos_token_id
                else:
                    doc_arr = np.empty(remaining, dtype=np.uint16)
                    if remaining > 1:
                        doc_arr[:-1] = token_ids[: remaining - 1]
                    doc_arr[-1] = tokenizer.eos_token_id
                val_buf.append_tokens(doc_arr, on_shard_written=_mark_completed)
                docs_val += 1

            if (
                train_buf.total_tokens() >= cfg.target_train_tokens
                and val_buf.total_tokens() >= cfg.target_val_tokens
            ):
                break

        if shard_completed:
            # NOTE: On mid-batch stop when targets are complete, final flush happens below.
            if not (
                train_buf.total_tokens() >= cfg.target_train_tokens
                and val_buf.total_tokens() >= cfg.target_val_tokens
            ):
                _commit_checkpoint(cursor_docs)
                print(
                    f"[prepare_data] Committed shard checkpoint at docs_seen={cursor_docs:,} | "
                    f"train={train_buf.total_tokens():,}/{cfg.target_train_tokens:,} | "
                    f"val={val_buf.total_tokens():,}/{cfg.target_val_tokens:,}"
                )

        return (
            train_buf.total_tokens() >= cfg.target_train_tokens
            and val_buf.total_tokens() >= cfg.target_val_tokens
        )

    start_time = time.time()
    last_log_time = start_time
    start_tokens = train_buf.total_tokens() + val_buf.total_tokens()
    stream_retries = 0
    pending_batch: List[Tuple[str, str]] = []
    done = (
        train_buf.total_tokens() >= cfg.target_train_tokens
        and val_buf.total_tokens() >= cfg.target_val_tokens
    )

    while not done:
        try:
            stream = _build_stream(docs_seen)
            for example in stream:
                docs_seen += 1
                raw_text = example.get("text") if isinstance(example, dict) else None
                cleaned = clean_and_validate_text(
                    raw_text, min_chars=cfg.min_doc_chars, max_chars=cfg.max_doc_chars
                )
                if cleaned is None:
                    docs_skipped_invalid += 1
                    continue

                doc_key = document_key_from_example(example, cleaned)
                split_name = assign_document_split(
                    doc_key,
                    val_bucket_mod=cfg.val_bucket_mod,
                    val_bucket_threshold=cfg.val_bucket_threshold,
                    salt=cfg.hash_salt,
                )

                # Never reassign documents from a full split to the other split (prevents leakage).
                if split_name == "train" and train_buf.total_tokens() >= cfg.target_train_tokens:
                    docs_skipped_full_split += 1
                    continue
                if split_name == "val" and val_buf.total_tokens() >= cfg.target_val_tokens:
                    docs_skipped_full_split += 1
                    continue

                pending_batch.append((split_name, cleaned))

                if len(pending_batch) >= encode_batch_size:
                    done = _flush_encoded_batch(pending_batch, docs_seen)
                    pending_batch.clear()
                    if done:
                        break

                    now = time.time()
                    if now - last_log_time >= log_interval_sec:
                        elapsed = now - start_time
                        cur_tokens = train_buf.total_tokens() + val_buf.total_tokens()
                        tok_per_s = (cur_tokens - start_tokens) / max(elapsed, 1e-6)
                        pct = 100.0 * cur_tokens / max(cfg.total_target_tokens, 1)
                        remaining_tok = max(0, cfg.total_target_tokens - cur_tokens)
                        eta_min = (remaining_tok / max(tok_per_s, 1.0)) / 60.0
                        print(
                            f"[prepare_data] {pct:6.2f}% | "
                            f"train={train_buf.total_tokens():,} | val={val_buf.total_tokens():,} | "
                            f"docs={docs_seen:,} (skip_inv={docs_skipped_invalid:,}) | "
                            f"{tok_per_s:,.0f} tok/s | ETA={eta_min:.1f} min"
                        )
                        last_log_time = now
            else:
                # Stream ended naturally: process any trailing docs in pending_batch.
                if pending_batch:
                    done = _flush_encoded_batch(pending_batch, docs_seen)
                    pending_batch.clear()
                if not done:
                    raise RuntimeError(
                        f"Source stream exhausted before reaching token targets! "
                        f"train={train_buf.total_tokens():,}/{cfg.target_train_tokens:,}, "
                        f"val={val_buf.total_tokens():,}/{cfg.target_val_tokens:,}"
                    )
        except Exception as exc:
            # Never retry deterministic errors like missing local file or exhausted stream.
            if isinstance(exc, (ValueError, FileNotFoundError, RuntimeError)):
                if "exhausted before reaching token targets" in str(exc) or source != "hf":
                    _commit_checkpoint(docs_seen)
                    raise
            if source != "hf" or stream_retries >= max_stream_retries:
                _commit_checkpoint(docs_seen)
                raise
            stream_retries += 1
            backoff = min(60.0, 2.0 ** min(stream_retries, 6))
            print(
                f"[prepare_data] Stream error ({type(exc).__name__}: {exc}). "
                f"Retry {stream_retries}/{max_stream_retries} in {backoff:.0f}s at docs_seen={docs_seen:,}..."
            )
            # Clear pending batch and roll back docs_seen by batch size? No: we only
            # incremented docs_seen for items added to pending_batch; commit buffer?
            # Safer: don't discard pending_batch; just skip to current docs_seen.
            time.sleep(backoff)

    # Flush final partial shards to disk.
    if train_buf.pending_tokens() > 0:
        train_buf.flush()
    if val_buf.pending_tokens() > 0:
        val_buf.flush()

    final_train_tokens = train_buf.total_written_to_disk
    final_val_tokens = val_buf.total_written_to_disk
    if final_train_tokens != cfg.target_train_tokens:
        raise RuntimeError(
            f"Final train token mismatch: {final_train_tokens} != {cfg.target_train_tokens}"
        )
    if final_val_tokens != cfg.target_val_tokens:
        raise RuntimeError(
            f"Final val token mismatch: {final_val_tokens} != {cfg.target_val_tokens}"
        )

    is_full_target = (
        source == "hf"
        and cfg.target_train_tokens == 4_000_000_000
        and cfg.target_val_tokens == 50_000_000
    )

    elapsed_total = time.time() - start_time
    metadata: Dict[str, Any] = {
        "complete": True,
        "is_subset": not is_full_target,
        "source": source,
        "dataset_name": cfg.dataset_name if source == "hf" else source,
        "dataset_config": cfg.dataset_config if source == "hf" else source,
        "dataset_split": cfg.dataset_split,
        "tokenizer_name": cfg.tokenizer_name,
        "tokenizer_backend": tokenizer.backend,
        "vocab_size": tokenizer.vocab_size,
        "eos_token_id": tokenizer.eos_token_id,
        "dtype": "uint16",
        "split_method": "blake2b_document_id_hash",
        "hash_salt": cfg.hash_salt,
        "val_bucket_mod": cfg.val_bucket_mod,
        "val_bucket_threshold": cfg.val_bucket_threshold,
        "train_tokens": final_train_tokens,
        "val_tokens": final_val_tokens,
        "total_tokens": final_train_tokens + final_val_tokens,
        "docs_seen": docs_seen,
        "docs_skipped_invalid": docs_skipped_invalid,
        "docs_skipped_full_split": docs_skipped_full_split,
        "docs_train": docs_train,
        "docs_val": docs_val,
        "train_shards": train_buf.completed_shards,
        "val_shards": val_buf.completed_shards,
        "elapsed_seconds": elapsed_total,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    _atomic_write_json(metadata_path, metadata)
    if progress_path.exists():
        # Retain a completed progress record for transparency.
        prog_done = dict(metadata)
        _atomic_write_json(progress_path, prog_done)
    if on_commit is not None:
        on_commit()

    print(
        f"[prepare_data] DONE in {elapsed_total / 60:.2f} min | "
        f"train={final_train_tokens:,} ({len(train_buf.completed_shards)} shards) | "
        f"val={final_val_tokens:,} ({len(val_buf.completed_shards)} shards) | "
        f"is_subset={metadata['is_subset']}"
    )
    return metadata


# ---------------------------------------------------------------------------
# Shard verification & memory-mapped dataset loader
# ---------------------------------------------------------------------------

def verify_dataset_shards(
    data_dir: str | Path,
    check_sha256: bool = True,
    sample_token_range_check: bool = True,
) -> Dict[str, Any]:
    """Validate metadata, file sizes, SHA-256 checksums, and token ID ranges."""
    root = Path(data_dir)
    meta_path = root / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {root}")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if not meta.get("complete"):
        raise RuntimeError(f"Dataset in {root} is NOT marked complete!")

    vocab_size = int(meta["vocab_size"])
    results: Dict[str, Any] = {}
    for split_name in ("train", "val"):
        shards = meta[f"{split_name}_shards"]
        total = _verify_existing_shards(root, shards, check_sha256=check_sha256)
        expected_total = int(meta[f"{split_name}_tokens"])
        if total != expected_total:
            raise RuntimeError(
                f"{split_name} shard sum ({total}) != metadata {split_name}_tokens ({expected_total})"
            )
        if sample_token_range_check:
            for s in shards:
                mm = np.memmap(root / s["path"], dtype=np.uint16, mode="r")
                max_id = int(mm.max()) if len(mm) > 0 else 0
                del mm
                if max_id >= vocab_size:
                    raise RuntimeError(
                        f"Token ID {max_id} >= vocab_size {vocab_size} in {s['path']}"
                    )
        results[split_name] = {"shards": len(shards), "tokens": total, "status": "OK"}

    results["is_subset"] = bool(meta.get("is_subset", False))
    results["total_tokens"] = results["train"]["tokens"] + results["val"]["tokens"]
    return results


def _numpy_to_long_tensor(arr: np.ndarray) -> torch.Tensor:
    """Convert a NumPy integer array to a torch.long tensor cleanly."""
    try:
        return torch.from_numpy(arr)
    except RuntimeError as exc:
        if "Numpy is not available" in str(exc):
            # Fallback when local PyTorch was built against NumPy 1.x while NumPy 2.x is installed.
            return torch.tensor(arr.tolist(), dtype=torch.long)
        raise


class ShardedTokenDataset:
    """Memory-mapped sequential uint16 shard loader with virtual concatenation.

    Never loads all shards into RAM. Keeps read-only np.memmap views and maps
    arbitrary global indices across shard boundaries with binary search.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        seq_len: int,
        seed: int = 1337,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self.data_dir = Path(data_dir)
        self.split = split
        self.seq_len = int(seq_len)

        meta_path = self.data_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"metadata.json not found in {self.data_dir}")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if not self.metadata.get("complete"):
            raise RuntimeError(f"Dataset at {self.data_dir} is incomplete.")

        shard_entries = self.metadata[f"{split}_shards"]
        if not shard_entries:
            raise RuntimeError(f"No shards found for split={split!r} in {self.data_dir}")

        self.shard_paths: List[Path] = []
        self.shard_lengths: List[int] = []
        self._memmaps: List[np.memmap] = []
        cum = [0]
        for entry in shard_entries:
            p = self.data_dir / entry["path"]
            if not p.exists():
                raise FileNotFoundError(f"Missing shard: {p}")
            expected_len = int(entry["tokens"])
            byte_len = p.stat().st_size
            if byte_len != expected_len * 2:
                raise RuntimeError(f"Shard {p} size mismatch: {byte_len} != {expected_len * 2}")
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            self.shard_paths.append(p)
            self.shard_lengths.append(expected_len)
            self._memmaps.append(mm)
            cum.append(cum[-1] + expected_len)

        self._cum_lengths = np.array(cum, dtype=np.int64)
        self.total_tokens = int(self._cum_lengths[-1])
        self.max_start = self.total_tokens - self.seq_len - 1
        if self.max_start <= 0:
            raise ValueError(
                f"Split {split!r} has only {self.total_tokens} tokens, "
                f"insufficient for seq_len={self.seq_len}."
            )

        self.rng = np.random.default_rng(seed)

    def _read_slice(self, start: int, length: int) -> np.ndarray:
        """Read `length` contiguous uint16 tokens across 1 or more memmap shards."""
        end = start + length
        out = np.empty(length, dtype=np.uint16)
        shard_idx = int(np.searchsorted(self._cum_lengths, start, side="right")) - 1
        written = 0
        pos = start
        while pos < end:
            shard_start = int(self._cum_lengths[shard_idx])
            shard_end = int(self._cum_lengths[shard_idx + 1])
            local_start = pos - shard_start
            take = min(end, shard_end) - pos
            out[written : written + take] = self._memmaps[shard_idx][
                local_start : local_start + take
            ]
            written += take
            pos += take
            shard_idx += 1
        return out

    def get_random_batch(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        pin_memory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample random contiguous sequences of length `seq_len` without loading shards into RAM."""
        starts = self.rng.integers(0, self.max_start + 1, size=batch_size, dtype=np.int64)
        x_np = np.empty((batch_size, self.seq_len), dtype=np.int64)
        y_np = np.empty((batch_size, self.seq_len), dtype=np.int64)
        window = self.seq_len + 1
        for i, s in enumerate(starts):
            chunk = self._read_slice(int(s), window)
            x_np[i] = chunk[:-1]
            y_np[i] = chunk[1:]

        x = _numpy_to_long_tensor(x_np)
        y = _numpy_to_long_tensor(y_np)
        target_device = torch.device(device)
        if target_device.type == "cuda":
            if pin_memory:
                x = x.pin_memory()
                y = y.pin_memory()
            return (
                x.to(target_device, non_blocking=pin_memory),
                y.to(target_device, non_blocking=pin_memory),
            )
        return x.to(target_device), y.to(target_device)

    def iter_sequential_batches(
        self,
        batch_size: int,
        max_batches: Optional[int] = None,
        device: torch.device | str = "cpu",
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Yield deterministic non-overlapping validation batches."""
        stride = self.seq_len
        n_windows = (self.total_tokens - 1) // stride
        if max_batches is not None:
            n_windows = min(n_windows, max_batches * batch_size)
        n_batches = n_windows // batch_size
        target_device = torch.device(device)

        window = self.seq_len + 1
        for b in range(n_batches):
            x_np = np.empty((batch_size, self.seq_len), dtype=np.int64)
            y_np = np.empty((batch_size, self.seq_len), dtype=np.int64)
            for i in range(batch_size):
                start = (b * batch_size + i) * stride
                chunk = self._read_slice(start, window)
                x_np[i] = chunk[:-1]
                y_np[i] = chunk[1:]
            yield (
                _numpy_to_long_tensor(x_np).to(target_device),
                _numpy_to_long_tensor(y_np).to(target_device),
            )

    def get_rng_state(self) -> Dict[str, Any]:
        return self.rng.bit_generator.state

    def set_rng_state(self, state: Dict[str, Any]) -> None:
        self.rng.bit_generator.state = state

    def close(self) -> None:
        for mm in self._memmaps:
            if hasattr(mm, "_mmap") and mm._mmap is not None:
                mm._mmap.close()
        self._memmaps.clear()

    def __enter__(self) -> "ShardedTokenDataset":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare FineWeb-Edu uint16 shards for Optimus")
    p.add_argument("--data-dir", type=str, default="data", help="Output directory (e.g. /data)")
    p.add_argument("--dataset-name", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", type=str, default="sample-10BT")
    p.add_argument("--dataset-split", type=str, default="train")
    p.add_argument("--source", choices=["hf", "local", "synthetic"], default="hf")
    p.add_argument("--local-input", type=str, default=None, help="Path for --source=local")
    p.add_argument("--train-tokens", type=int, default=4_000_000_000)
    p.add_argument("--val-tokens", type=int, default=50_000_000)
    p.add_argument("--train-shard-tokens", type=int, default=100_000_000)
    p.add_argument("--val-shard-tokens", type=int, default=25_000_000)
    p.add_argument("--tokenizer", choices=["auto", "tiktoken", "hf"], default="auto")
    p.add_argument("--num-threads", type=int, default=max(1, (os.cpu_count() or 4)))
    p.add_argument("--encode-batch-size", type=int, default=512)
    p.add_argument("--no-resume", action="store_true", help="Ignore existing progress.json")
    p.add_argument("--verify-only", action="store_true", help="Only verify completed shards")
    p.add_argument("--skip-sha256", action="store_true", help="Skip SHA-256 during --verify-only")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.verify_only:
        report = verify_dataset_shards(
            args.data_dir,
            check_sha256=not args.skip_sha256,
            sample_token_range_check=True,
        )
        print(json.dumps(report, indent=2))
        return 0

    cfg = DataConfig(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        dataset_split=args.dataset_split,
        target_train_tokens=args.train_tokens,
        target_val_tokens=args.val_tokens,
        train_shard_tokens=min(args.train_shard_tokens, args.train_tokens),
        val_shard_tokens=min(args.val_shard_tokens, args.val_tokens),
        data_dir=args.data_dir,
    )
    prepare_dataset(
        cfg=cfg,
        source=args.source,
        local_input=args.local_input,
        tokenizer_backend=args.tokenizer,
        num_threads=args.num_threads,
        encode_batch_size=args.encode_batch_size,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
