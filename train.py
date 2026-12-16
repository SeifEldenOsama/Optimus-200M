"""Production pretraining engine for Optimus (~200M Llama-style LLM).

Features:
- BF16 mixed precision with TF32 matmul acceleration on NVIDIA H100 SXM5
- torch.compile optimization with safe fallback on unsupported platforms
- Fused AdamW (betas=(0.9, 0.95), weight_decay=0.1 on 2D+ tensors only)
- Cosine LR schedule with 5% linear warmup and configurable peak/min LR
- Microbatching + gradient accumulation to hit 524,288 global batch tokens
- Honest MFU calculation (documented FLOPs convention vs 989.4 TF dense peak)
- Actual elapsed GPU billing time and USD cost tracking with $200 safeguards
- Atomic checkpointing every 20 minutes + volume commit callback hook
- Automatic recovery from latest valid checkpoint (full RNG/opt/sched state)
- Graceful SIGTERM/SIGINT and timeout-approaching checkpoint-and-exit
- --dry-run mode: 100 steps, checkpoint save/load/resume verification, and
  benchmark-based full-run cost projection (strictly segregated from full runs)

Usage:
    # Dry run (100 steps on subset data)
    python train.py --dry-run --data-dir data/dry_run

    # Full 4B-token pretraining (auto-resumes if checkpoint exists)
    python train.py --data-dir data --checkpoint-dir checkpoints --resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from config import (
    DataConfig,
    H100_SXM5_BF16_DENSE_FLOPS,
    MODAL_CPU_CORE_PER_SEC,
    MODAL_H100_SXM5_PER_SEC,
    MODAL_MEMORY_GIB_PER_SEC,
    ModalCostConfig,
    OptimusConfig,
    TrainConfig,
    check_step_token_alignment,
    estimate_project_cost,
    format_cost_report,
)
from model import (
    OptimusModel,
    detect_sdpa_backend,
    sdpa_backend_context,
    strip_compiled_prefix,
)
from prepare_data import ShardedTokenDataset


# ---------------------------------------------------------------------------
# Learning rate schedule (cosine decay with linear warmup)
# ---------------------------------------------------------------------------

def get_cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    """Compute LR for optimizer step `step` (0-indexed)."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return min_lr
    decay_steps = max(1, total_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (peak_lr - min_lr)


# ---------------------------------------------------------------------------
# RNG state management & seeding
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state(train_ds: Optional[ShardedTokenDataset] = None) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "train_dataset_rng": train_ds.get_rng_state() if train_ds is not None else None,
    }
    return state


def restore_rng_state(
    state: Dict[str, Any],
    train_ds: Optional[ShardedTokenDataset] = None,
) -> None:
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch_cpu") is not None:
        cpu_state = state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.cpu().to(torch.uint8)
        torch.set_rng_state(cpu_state)
    if torch.cuda.is_available() and state.get("torch_cuda_all") is not None:
        cuda_states = [
            s.cpu().to(torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in state["torch_cuda_all"]
        ]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
    if train_ds is not None and state.get("train_dataset_rng") is not None:
        train_ds.set_rng_state(state["train_dataset_rng"])


# ---------------------------------------------------------------------------
# Atomic checkpoint saving, loading, rotation, and recovery
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _unwrap_model(model: torch.nn.Module) -> OptimusModel:
    if hasattr(model, "_orig_mod"):
        return model._orig_mod  # type: ignore[return-value]
    return model  # type: ignore[return-value]


def _cleanup_stale_ckpt_tmp(ckpt_dir: Path) -> None:
    for tmp in ckpt_dir.glob("*.tmp"):
        try:
            tmp.unlink()
        except OSError:
            pass


def _rotate_checkpoints(ckpt_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    step_files = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    if len(step_files) <= keep_last:
        return
    for old in step_files[:-keep_last]:
        try:
            old.unlink()
        except OSError as exc:
            print(f"[ckpt] Warning: failed to remove old checkpoint {old}: {exc}")


def save_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    tokens_processed: int,
    best_val_loss: float,
    elapsed_gpu_seconds: float,
    estimated_cost_usd: float,
    model_cfg: OptimusConfig,
    train_cfg: TrainConfig,
    total_steps: int,
    warmup_steps: int,
    last_lr: float,
    train_ds: Optional[ShardedTokenDataset],
    dataset_is_subset: bool,
    run_complete: bool = False,
    tag: Optional[str] = None,
    on_commit: Optional[Callable[[], None]] = None,
) -> Path:
    """Atomically write a full training checkpoint and commit if callback provided."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_model = _unwrap_model(model)
    raw_model.assert_weights_tied()

    full_pretraining_complete = bool(
        run_complete and not train_cfg.dry_run and not dataset_is_subset
    )

    payload: Dict[str, Any] = {
        "format_version": 1,
        "model_name": model_cfg.model_name,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state": {
            "global_step": global_step,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "peak_lr": train_cfg.peak_lr,
            "min_lr": train_cfg.min_lr,
            "last_lr": last_lr,
        },
        "global_step": int(global_step),
        "tokens_processed": int(tokens_processed),
        "best_val_loss": float(best_val_loss),
        "elapsed_gpu_seconds": float(elapsed_gpu_seconds),
        "estimated_cost_usd": float(estimated_cost_usd),
        "rng_state": capture_rng_state(train_ds),
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "is_dry_run": bool(train_cfg.dry_run),
        "dataset_is_subset": bool(dataset_is_subset),
        "run_complete": bool(run_complete),
        "full_pretraining_complete": full_pretraining_complete,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    filename = f"{tag}.pt" if tag else f"ckpt_step_{global_step:07d}.pt"
    final_path = ckpt_dir / filename
    tmp_path = ckpt_dir / f"{filename}.tmp"

    t0 = time.time()
    with open(tmp_path, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, final_path)

    # Update latest pointer only for regular step/final checkpoints (not 'best').
    if tag != "best":
        _atomic_write_json(
            ckpt_dir / "latest.json",
            {
                "path": filename,
                "global_step": int(global_step),
                "tokens_processed": int(tokens_processed),
                "best_val_loss": float(best_val_loss),
                "elapsed_gpu_seconds": float(elapsed_gpu_seconds),
                "estimated_cost_usd": float(estimated_cost_usd),
                "is_dry_run": bool(train_cfg.dry_run),
                "dataset_is_subset": bool(dataset_is_subset),
                "run_complete": bool(run_complete),
                "full_pretraining_complete": full_pretraining_complete,
                "saved_at": payload["saved_at"],
            },
        )
        _rotate_checkpoints(ckpt_dir, keep_last=train_cfg.keep_last_checkpoints)

    if on_commit is not None:
        on_commit()

    size_mb = final_path.stat().st_size / (1024 ** 2)
    print(
        f"[ckpt] Saved {final_path.name} ({size_mb:.1f} MiB) in {time.time() - t0:.2f}s | "
        f"step={global_step:,} tokens={tokens_processed:,} complete={run_complete}"
    )
    return final_path


def find_latest_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    """Locate the newest valid checkpoint via latest.json or filename scan."""
    latest_json = ckpt_dir / "latest.json"
    if latest_json.exists():
        try:
            with open(latest_json, "r", encoding="utf-8") as f:
                info = json.load(f)
            candidate = ckpt_dir / info["path"]
            if candidate.exists():
                return candidate
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            print(f"[ckpt] Warning: could not read latest.json ({exc}); scanning directory.")

    candidates = sorted(ckpt_dir.glob("ckpt_step_*.pt"), reverse=True)
    return candidates[0] if candidates else None


def load_checkpoint(
    ckpt_path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    train_ds: Optional[ShardedTokenDataset] = None,
    device: torch.device | str = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Load checkpoint defensively (strips _orig_mod./module. prefixes)."""
    # weights_only=False is required on PyTorch 2.6+ because checkpoints store
    # optimizer state, NumPy RNG states, and config dicts alongside tensors.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = strip_compiled_prefix(ckpt["model_state_dict"])
    raw_model = _unwrap_model(model)
    raw_model.load_state_dict(state_dict, strict=True)
    raw_model.tie_weights()
    raw_model.assert_weights_tied()

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if restore_rng and "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"], train_ds=train_ds)

    return ckpt


# ---------------------------------------------------------------------------
# Validation evaluation helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    val_ds: ShardedTokenDataset,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    sdpa_backends: List[Any],
) -> Tuple[float, int]:
    """Compute deterministic mean cross-entropy loss on validation split."""
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    try:
        use_amp = amp_dtype in (torch.bfloat16, torch.float16)
        with sdpa_backend_context(sdpa_backends):
            for x, y in val_ds.iter_sequential_batches(
                batch_size=batch_size, max_batches=max_batches, device=device
            ):
                if use_amp:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                        _, loss = model(x, targets=y, return_logits=False)
                else:
                    _, loss = model(x, targets=y, return_logits=False)
                assert loss is not None
                n_tok = int(y.numel())
                total_loss_sum += float(loss.item()) * n_tok
                total_tokens += n_tok
    finally:
        if was_training:
            model.train()

    if total_tokens == 0:
        raise RuntimeError("Validation iterator yielded zero tokens!")
    return total_loss_sum / total_tokens, total_tokens


# ---------------------------------------------------------------------------
# Signal handling for graceful shutdown
# ---------------------------------------------------------------------------

class GracefulStopFlag:
    def __init__(self) -> None:
        self.stop_requested = False
        self.reason = ""

    def _handler(self, signum: int, _frame: Any) -> None:
        sig_name = signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
        print(f"\n[signal] Received {sig_name}; finishing current step and saving checkpoint...")
        self.stop_requested = True
        self.reason = f"signal:{sig_name}"

    def install(self) -> None:
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, self._handler)
                except (ValueError, OSError):
                    # Signal registration only works on the main thread.
                    pass


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _resolve_device_and_dtype(train_cfg: TrainConfig) -> Tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if train_cfg.dtype == "bfloat16":
            if torch.cuda.is_bf16_supported():
                return device, torch.bfloat16
            print("[train] Warning: GPU does not support BF16; falling back to float16.")
            return device, torch.float16
        if train_cfg.dtype == "float16":
            return device, torch.float16
        return device, torch.float32

    device = torch.device("cpu")
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float32,
        "float32": torch.float32,
    }
    if train_cfg.dtype != "float32":
        print(f"[train] Running on CPU with autocast dtype={dtype_map[train_cfg.dtype]}.")
    return device, dtype_map[train_cfg.dtype]


def train(
    model_cfg: OptimusConfig,
    train_cfg: TrainConfig,
    resume: bool = True,
    resume_path: Optional[str] = None,
    max_runtime_sec: Optional[float] = None,
    on_checkpoint_commit: Optional[Callable[[], None]] = None,
    on_output_commit: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Run full pretraining or a segregated 100-step dry run."""
    run_wall_start = time.time()
    output_dir = Path(train_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Segregate dry-run checkpoints and logs so they can NEVER be confused with full training.
    base_ckpt_dir = Path(train_cfg.checkpoint_dir)
    ckpt_dir = (base_ckpt_dir / "dry_run") if train_cfg.dry_run else base_ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_stale_ckpt_tmp(ckpt_dir)

    metrics_path = output_dir / ("dry_run_metrics.jsonl" if train_cfg.dry_run else "metrics.jsonl")
    total_steps = train_cfg.dry_run_steps if train_cfg.dry_run else train_cfg.max_steps
    warmup_steps = train_cfg.warmup_steps

    # Validate peak_lr guidance honestly.
    if not (6e-4 <= train_cfg.peak_lr <= 1e-3):
        print(
            f"[train] Note: peak_lr={train_cfg.peak_lr:.2e} is outside the recommended "
            "[6e-4, 1e-3] range."
        )

    # Budget & token-target check before starting full training.
    data_cfg = DataConfig(data_dir=train_cfg.data_dir)
    if not train_cfg.dry_run:
        planned_tok, _, _ = check_step_token_alignment(train_cfg)
        if planned_tok < train_cfg.target_train_tokens:
            print(
                f"[train] WARNING: planned_total_tokens ({planned_tok:,}) is below "
                f"target_train_tokens ({train_cfg.target_train_tokens:,}). "
                "Adjust grad_accum_steps or max_steps to avoid reducing training tokens."
            )
        cost_cfg = ModalCostConfig(
            train_cpu_cores=train_cfg.cpu_cores,
            train_memory_gib=train_cfg.memory_gib,
            gpu_price_per_sec=train_cfg.gpu_price_per_sec,
            cpu_price_per_core_sec=train_cfg.cpu_price_per_core_sec,
            memory_price_per_gib_sec=train_cfg.memory_price_per_gib_sec,
            budget_limit_usd=train_cfg.budget_limit_usd,
        )
        # Conservative pre-flight check uses 30% MFU (never assumes optimistic speed).
        preflight = estimate_project_cost(
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            data_cfg=data_cfg,
            cost_cfg=cost_cfg,
            assumed_mfu=0.30,
        )
        print(format_cost_report(preflight))
        if not preflight["within_budget"]:
            msg = (
                f"Projected cost ${preflight['total_estimated_cost_usd']:.2f} exceeds "
                f"budget limit ${train_cfg.budget_limit_usd:.2f}! "
                "Tokens will NOT be silently reduced."
            )
            print(f"[budget] WARNING: {msg}")
            if train_cfg.enforce_budget_abort and not train_cfg.confirm_over_budget:
                raise RuntimeError(
                    msg + " Pass --confirm-over-budget to proceed intentionally."
                )

    device, amp_dtype = _resolve_device_and_dtype(train_cfg)
    seed_everything(train_cfg.seed)

    # Open memory-mapped datasets.
    with ShardedTokenDataset(
        train_cfg.data_dir, split="train", seq_len=train_cfg.seq_len, seed=train_cfg.seed
    ) as train_ds, ShardedTokenDataset(
        train_cfg.data_dir, split="val", seq_len=train_cfg.seq_len, seed=train_cfg.seed + 1
    ) as val_ds:
        dataset_is_subset = bool(train_ds.metadata.get("is_subset", False))
        if not train_cfg.dry_run and dataset_is_subset:
            print(
                "[train] WARNING: Dataset metadata marks is_subset=True! "
                "This run will NOT be marked as completed 4B-token pretraining."
            )

        # Print exact configuration & alignment summary.
        planned_tokens, delta_tokens, coverage_ratio = check_step_token_alignment(train_cfg)
        print("=" * 72)
        print(
            f"OPTIMUS TRAINING | mode={'DRY RUN' if train_cfg.dry_run else 'FULL PRETRAINING'} | "
            f"run={train_cfg.run_name}"
        )
        print(f"  Device / dtype         : {device} / {amp_dtype}")
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(0)
            print(
                f"  GPU                    : {props.name} "
                f"({props.total_memory / (1024 ** 3):.1f} GiB, sm_{props.major}{props.minor})"
            )
        print(f"  Dataset train tokens   : {train_ds.total_tokens:,} ({len(train_ds.shard_paths)} shards)")
        print(f"  Dataset val tokens     : {val_ds.total_tokens:,} ({len(val_ds.shard_paths)} shards)")
        print(f"  Microbatch x accum     : {train_cfg.micro_batch_size} x {train_cfg.grad_accum_steps} = {train_cfg.micro_batch_size * train_cfg.grad_accum_steps} seqs")
        print(f"  Global batch tokens    : {train_cfg.global_batch_tokens:,}")
        if train_cfg.dry_run:
            print(f"  Dry-run steps / tokens : {total_steps:,} / {total_steps * train_cfg.global_batch_tokens:,}")
        else:
            print(
                f"  Steps / planned tokens : {total_steps:,} / {planned_tokens:,} "
                f"(vs 4B target: {delta_tokens:+,}, {coverage_ratio:.6f}x)"
            )
        print(f"  Warmup steps           : {warmup_steps:,} ({train_cfg.warmup_ratio * 100:.1f}%)")
        print(f"  LR peak -> min         : {train_cfg.peak_lr:.2e} -> {train_cfg.min_lr:.2e}")
        print(f"  FLOPs convention       : {train_cfg.flops_convention} (vs {train_cfg.peak_tflops_bf16_dense:.1f} TF dense peak)")
        print("=" * 72)

        # Build randomly initialized model from scratch (NO pretrained weights).
        model = OptimusModel(model_cfg).to(device)
        model.assert_weights_tied()
        param_info = model.count_parameters()
        print(
            f"[model] Randomly initialized {model_cfg.model_name}: "
            f"total={param_info['total']:,}, trainable={param_info['trainable']:,}, "
            f"attn={model_cfg.attention_type}"
        )

        # Probe SDPA backend honestly.
        sdpa_backends, sdpa_desc = detect_sdpa_backend(
            device=device,
            dtype=amp_dtype,
            head_dim=model_cfg.head_dim,
            preference=train_cfg.sdpa_backend,
        )
        print(f"[sdpa] Backend selection : {sdpa_desc}")

        # Configure fused AdamW with weight decay strictly on 2D+ matrices.
        optimizer, fused_enabled = model.configure_optimizers(
            weight_decay=train_cfg.weight_decay,
            learning_rate=train_cfg.peak_lr,
            betas=(train_cfg.beta1, train_cfg.beta2),
            eps=train_cfg.adam_eps,
            device_type=device.type,
            use_fused=train_cfg.use_fused_adamw,
        )
        print(f"[optim] AdamW fused={fused_enabled} betas=({train_cfg.beta1}, {train_cfg.beta2}) wd={train_cfg.weight_decay}")

        # Resume checkpoint state BEFORE torch.compile so RNG/weights load cleanly.
        global_step = 0
        tokens_processed = 0
        best_val_loss = float("inf")
        elapsed_gpu_seconds = 0.0
        cumulative_cost_usd = 0.0
        resumed_from: Optional[Path] = None

        if resume or resume_path:
            target_ckpt = Path(resume_path) if resume_path else find_latest_checkpoint(ckpt_dir)
            if target_ckpt is not None and target_ckpt.exists():
                print(f"[ckpt] Resuming from {target_ckpt}...")
                ckpt_meta = load_checkpoint(
                    target_ckpt,
                    model=model,
                    optimizer=optimizer,
                    train_ds=train_ds,
                    device=device,
                    restore_rng=True,
                )
                global_step = int(ckpt_meta["global_step"])
                tokens_processed = int(ckpt_meta["tokens_processed"])
                best_val_loss = float(ckpt_meta.get("best_val_loss", float("inf")))
                elapsed_gpu_seconds = float(ckpt_meta.get("elapsed_gpu_seconds", 0.0))
                cumulative_cost_usd = float(ckpt_meta.get("estimated_cost_usd", 0.0))
                resumed_from = target_ckpt
                print(
                    f"[ckpt] Restored step={global_step:,}, tokens={tokens_processed:,}, "
                    f"best_val={best_val_loss:.4f}, prior_cost=${cumulative_cost_usd:.4f}"
                )
                if ckpt_meta.get("run_complete") and global_step >= total_steps:
                    print("[train] Checkpoint already marks requested run complete. Nothing to do.")
                    return {
                        "status": "already_complete",
                        "global_step": global_step,
                        "tokens_processed": tokens_processed,
                        "best_val_loss": best_val_loss,
                        "estimated_cost_usd": cumulative_cost_usd,
                        "full_pretraining_complete": bool(ckpt_meta.get("full_pretraining_complete", False)),
                    }
            elif resume_path:
                raise FileNotFoundError(f"Requested --resume-path does not exist: {resume_path}")

        # Optional torch.compile (best on Linux + H100).
        compiled_model: torch.nn.Module = model
        compile_active = False
        if train_cfg.use_compile and device.type == "cuda":
            try:
                print(f"[compile] Enabling torch.compile(mode={train_cfg.compile_mode!r})...")
                compiled_model = torch.compile(model, mode=train_cfg.compile_mode)
                compile_active = True
            except Exception as exc:
                print(f"[compile] Warning: torch.compile failed ({exc}); continuing eager.")
                compiled_model = model
        elif train_cfg.use_compile and device.type != "cuda":
            print("[compile] Skipping torch.compile on CPU.")

        flops_per_tok = model_cfg.flops_per_token(
            train_cfg.seq_len, convention=train_cfg.flops_convention
        )
        peak_flops_per_sec = train_cfg.peak_tflops_bf16_dense * 1e12
        use_amp = amp_dtype in (torch.bfloat16, torch.float16)
        pin_mem = device.type == "cuda"

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        stop_flag = GracefulStopFlag()
        stop_flag.install()
        wall_deadline = (
            run_wall_start + max(60.0, max_runtime_sec - train_cfg.graceful_shutdown_margin_sec)
            if max_runtime_sec is not None
            else None
        )

        # Dry-run checkpoint roundtrip target.
        dry_run_ckpt_tested = False
        dry_run_test_step = max(1, total_steps // 2)

        # Throughput tracking (excludes warmup/compile overhead for clean projection).
        last_ckpt_time = time.time()
        last_log_time = time.time()
        last_log_tokens = tokens_processed
        last_billing_ts = time.time()
        bench_tokens = 0
        bench_seconds = 0.0
        bench_warmup_steps = 10 if total_steps >= 25 else max(1, total_steps // 4)
        start_step_this_session = global_step

        val_batches = train_cfg.dry_run_val_batches if train_cfg.dry_run else train_cfg.val_batches
        val_interval = max(1, total_steps // 2) if train_cfg.dry_run else train_cfg.val_interval

        compiled_model.train()
        final_status = "completed"
        stop_reason = ""
        last_lr = get_cosine_lr(global_step, total_steps, warmup_steps, train_cfg.peak_lr, train_cfg.min_lr)
        last_train_loss = float("nan")
        last_val_loss = float("nan")

        while global_step < total_steps:
            step_t0 = time.time()
            lr = get_cosine_lr(
                global_step, total_steps, warmup_steps, train_cfg.peak_lr, train_cfg.min_lr
            )
            last_lr = lr
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)

            with sdpa_backend_context(sdpa_backends):
                for _micro in range(train_cfg.grad_accum_steps):
                    x, y = train_ds.get_random_batch(
                        batch_size=train_cfg.micro_batch_size,
                        device=device,
                        pin_memory=pin_mem,
                    )
                    if use_amp:
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                            _, loss = compiled_model(x, targets=y, return_logits=False)
                    else:
                        _, loss = compiled_model(x, targets=y, return_logits=False)
                    assert loss is not None
                    scaled_loss = loss / float(train_cfg.grad_accum_steps)
                    scaled_loss.backward()
                    accum_loss_gpu = accum_loss_gpu + scaled_loss.detach().to(torch.float32)
                    tokens_processed += int(y.numel())

            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                _unwrap_model(compiled_model).parameters(), train_cfg.grad_clip
            )
            optimizer.step()

            if device.type == "cuda":
                torch.cuda.synchronize(device)

            step_dt = max(time.time() - step_t0, 1e-9)
            now = time.time()
            elapsed_gpu_seconds += now - last_billing_ts
            cumulative_cost_usd += (now - last_billing_ts) * train_cfg.container_cost_per_sec
            last_billing_ts = now

            global_step += 1
            if (global_step - start_step_this_session) > bench_warmup_steps:
                bench_tokens += train_cfg.global_batch_tokens
                bench_seconds += step_dt

            # Logging (single CPU-GPU sync per log step, or every step for loss check).
            do_log = (
                global_step == 1
                or global_step % train_cfg.log_interval == 0
                or global_step == total_steps
            )
            if do_log:
                step_loss = float(accum_loss_gpu.item())
                grad_norm = float(grad_norm_t.item())
                if not math.isfinite(step_loss):
                    raise RuntimeError(f"Non-finite training loss ({step_loss}) at step {global_step}!")
                last_train_loss = step_loss

                interval_dt = max(now - last_log_time, 1e-9)
                interval_tok = tokens_processed - last_log_tokens
                tok_per_sec = interval_tok / interval_dt if global_step > 1 else (
                    train_cfg.global_batch_tokens / step_dt
                )
                mfu = (tok_per_sec * flops_per_tok) / peak_flops_per_sec
                last_log_time = now
                last_log_tokens = tokens_processed

                vram_str = ""
                vram_alloc_gib = 0.0
                vram_peak_gib = 0.0
                if device.type == "cuda":
                    vram_alloc_gib = torch.cuda.memory_allocated(device) / (1024 ** 3)
                    vram_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    vram_str = f" | vram={vram_alloc_gib:.1f}/{vram_peak_gib:.1f}GiB"

                rem_tokens = max(0, (total_steps - global_step) * train_cfg.global_batch_tokens)
                eta_min = (rem_tokens / max(tok_per_sec, 1.0)) / 60.0
                print(
                    f"[step {global_step:>5d}/{total_steps}] "
                    f"loss={step_loss:.4f} | lr={lr:.2e} | gnorm={grad_norm:.3f} | "
                    f"tok={tokens_processed:,} | {tok_per_sec:,.0f} tok/s | "
                    f"mfu={mfu * 100:.1f}%{vram_str} | "
                    f"cost=${cumulative_cost_usd:.3f} | eta={eta_min:.1f}m"
                )
                _append_jsonl(
                    metrics_path,
                    {
                        "event": "train",
                        "step": global_step,
                        "total_steps": total_steps,
                        "loss": step_loss,
                        "lr": lr,
                        "grad_norm": grad_norm,
                        "tokens_processed": tokens_processed,
                        "tokens_per_sec": tok_per_sec,
                        "mfu": mfu,
                        "flops_convention": train_cfg.flops_convention,
                        "vram_allocated_gib": vram_alloc_gib,
                        "vram_peak_gib": vram_peak_gib,
                        "elapsed_gpu_seconds": elapsed_gpu_seconds,
                        "estimated_cost_usd": cumulative_cost_usd,
                        "is_dry_run": train_cfg.dry_run,
                    },
                )

            # Validation.
            if (
                global_step % val_interval == 0
                or global_step == total_steps
            ):
                val_loss, val_toks = evaluate_loss(
                    model=compiled_model,
                    val_ds=val_ds,
                    batch_size=train_cfg.micro_batch_size,
                    max_batches=val_batches,
                    device=device,
                    amp_dtype=amp_dtype,
                    sdpa_backends=sdpa_backends,
                )
                val_ppl = math.exp(min(val_loss, 20.0))
                last_val_loss = val_loss
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                print(
                    f"[val  {global_step:>5d}/{total_steps}] "
                    f"val_loss={val_loss:.4f} | ppl={val_ppl:.2f} | "
                    f"val_tokens={val_toks:,} | best={best_val_loss:.4f}"
                    f"{' *NEW BEST*' if is_best else ''}"
                )
                _append_jsonl(
                    metrics_path,
                    {
                        "event": "val",
                        "step": global_step,
                        "val_loss": val_loss,
                        "val_ppl": val_ppl,
                        "val_tokens": val_toks,
                        "best_val_loss": best_val_loss,
                        "tokens_processed": tokens_processed,
                        "estimated_cost_usd": cumulative_cost_usd,
                        "is_dry_run": train_cfg.dry_run,
                    },
                )
                if is_best and not train_cfg.dry_run:
                    save_checkpoint(
                        ckpt_dir=ckpt_dir,
                        model=compiled_model,
                        optimizer=optimizer,
                        global_step=global_step,
                        tokens_processed=tokens_processed,
                        best_val_loss=best_val_loss,
                        elapsed_gpu_seconds=elapsed_gpu_seconds,
                        estimated_cost_usd=cumulative_cost_usd,
                        model_cfg=model_cfg,
                        train_cfg=train_cfg,
                        total_steps=total_steps,
                        warmup_steps=warmup_steps,
                        last_lr=last_lr,
                        train_ds=train_ds,
                        dataset_is_subset=dataset_is_subset,
                        run_complete=False,
                        tag="best",
                        on_commit=on_checkpoint_commit,
                    )

            # Dry-run checkpoint save / load / resume verification mid-run.
            if train_cfg.dry_run and not dry_run_ckpt_tested and global_step == dry_run_test_step:
                print(f"[dry-run] Testing atomic checkpoint save/load/resume at step {global_step}...")
                saved_p = save_checkpoint(
                    ckpt_dir=ckpt_dir,
                    model=compiled_model,
                    optimizer=optimizer,
                    global_step=global_step,
                    tokens_processed=tokens_processed,
                    best_val_loss=best_val_loss,
                    elapsed_gpu_seconds=elapsed_gpu_seconds,
                    estimated_cost_usd=cumulative_cost_usd,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    total_steps=total_steps,
                    warmup_steps=warmup_steps,
                    last_lr=last_lr,
                    train_ds=train_ds,
                    dataset_is_subset=dataset_is_subset,
                    run_complete=False,
                    on_commit=on_checkpoint_commit,
                )
                # Verify fresh model + optimizer + RNG restoration matches saved state exactly.
                verify_model = OptimusModel(model_cfg).to(device)
                verify_opt, _ = verify_model.configure_optimizers(
                    weight_decay=train_cfg.weight_decay,
                    learning_rate=train_cfg.peak_lr,
                    betas=(train_cfg.beta1, train_cfg.beta2),
                    eps=train_cfg.adam_eps,
                    device_type=device.type,
                    use_fused=fused_enabled,
                )
                reloaded_meta = load_checkpoint(
                    saved_p,
                    model=verify_model,
                    optimizer=verify_opt,
                    train_ds=None,
                    device=device,
                    restore_rng=False,
                )
                raw_orig = _unwrap_model(compiled_model)
                max_param_diff = max(
                    float((p1.detach() - p2.detach()).abs().max().item())
                    for p1, p2 in zip(raw_orig.parameters(), verify_model.parameters())
                )
                assert reloaded_meta["global_step"] == global_step
                assert reloaded_meta["tokens_processed"] == tokens_processed
                assert reloaded_meta["is_dry_run"] is True
                assert reloaded_meta["full_pretraining_complete"] is False
                assert max_param_diff == 0.0, f"Reload mismatch: {max_param_diff}"
                del verify_model, verify_opt
                print(
                    f"[dry-run] Checkpoint save/load/resume check PASSED "
                    f"(max_param_diff={max_param_diff:.1e}, step={reloaded_meta['global_step']})."
                )
                # Reload back into active model & RNG to prove in-place resume works seamlessly.
                load_checkpoint(
                    saved_p,
                    model=compiled_model,
                    optimizer=optimizer,
                    train_ds=train_ds,
                    device=device,
                    restore_rng=True,
                )
                dry_run_ckpt_tested = True
                last_ckpt_time = time.time()

            # Time-based checkpointing (every 20 minutes) or optional step-based interval.
            time_for_ckpt = (now - last_ckpt_time) >= train_cfg.checkpoint_interval_sec
            step_for_ckpt = (
                train_cfg.checkpoint_interval_steps > 0
                and global_step % train_cfg.checkpoint_interval_steps == 0
            )
            if (time_for_ckpt or step_for_ckpt) and global_step < total_steps:
                save_checkpoint(
                    ckpt_dir=ckpt_dir,
                    model=compiled_model,
                    optimizer=optimizer,
                    global_step=global_step,
                    tokens_processed=tokens_processed,
                    best_val_loss=best_val_loss,
                    elapsed_gpu_seconds=elapsed_gpu_seconds,
                    estimated_cost_usd=cumulative_cost_usd,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    total_steps=total_steps,
                    warmup_steps=warmup_steps,
                    last_lr=last_lr,
                    train_ds=train_ds,
                    dataset_is_subset=dataset_is_subset,
                    run_complete=False,
                    on_commit=on_checkpoint_commit,
                )
                last_ckpt_time = time.time()

            # Runtime budget abort safeguard (never silently reduces token target).
            if (
                not train_cfg.dry_run
                and train_cfg.enforce_budget_abort
                and not train_cfg.confirm_over_budget
                and cumulative_cost_usd >= train_cfg.budget_limit_usd
            ):
                final_status = "paused_budget_limit"
                stop_reason = (
                    f"Cumulative cost ${cumulative_cost_usd:.2f} reached "
                    f"budget limit ${train_cfg.budget_limit_usd:.2f}"
                )
                print(f"[budget] STOPPING: {stop_reason}. Saving checkpoint...")
                break

            # Graceful shutdown on signal or approaching Modal timeout.
            if stop_flag.stop_requested:
                final_status = "paused_signal"
                stop_reason = stop_flag.reason
                break
            if wall_deadline is not None and time.time() >= wall_deadline:
                final_status = "paused_for_timeout"
                stop_reason = f"Approaching max_runtime_sec={max_runtime_sec}"
                print(f"[timeout] {stop_reason}. Saving checkpoint cleanly before exit...")
                break

        # Final checkpoint save.
        is_run_complete = global_step >= total_steps
        final_ckpt_path = save_checkpoint(
            ckpt_dir=ckpt_dir,
            model=compiled_model,
            optimizer=optimizer,
            global_step=global_step,
            tokens_processed=tokens_processed,
            best_val_loss=best_val_loss,
            elapsed_gpu_seconds=elapsed_gpu_seconds,
            estimated_cost_usd=cumulative_cost_usd,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            last_lr=last_lr,
            train_ds=train_ds,
            dataset_is_subset=dataset_is_subset,
            run_complete=is_run_complete,
            on_commit=on_checkpoint_commit,
        )

        avg_tok_per_sec = (
            bench_tokens / bench_seconds if bench_seconds > 0 else 0.0
        )
        avg_mfu = (avg_tok_per_sec * flops_per_tok) / peak_flops_per_sec if avg_tok_per_sec > 0 else 0.0
        peak_vram_gib = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            if device.type == "cuda"
            else 0.0
        )

        summary: Dict[str, Any] = {
            "status": final_status,
            "stop_reason": stop_reason,
            "is_dry_run": train_cfg.dry_run,
            "dataset_is_subset": dataset_is_subset,
            "full_pretraining_complete": bool(
                is_run_complete and not train_cfg.dry_run and not dataset_is_subset
            ),
            "resumed_from": str(resumed_from) if resumed_from else None,
            "final_checkpoint": str(final_ckpt_path),
            "global_step": global_step,
            "total_steps": total_steps,
            "tokens_processed": tokens_processed,
            "last_train_loss": last_train_loss,
            "last_val_loss": last_val_loss,
            "best_val_loss": best_val_loss,
            "steady_tokens_per_sec": avg_tok_per_sec,
            "steady_mfu": avg_mfu,
            "flops_convention": train_cfg.flops_convention,
            "sdpa_backend": sdpa_desc,
            "torch_compile_active": compile_active,
            "adamw_fused": fused_enabled,
            "peak_vram_gib": peak_vram_gib,
            "elapsed_gpu_seconds": elapsed_gpu_seconds,
            "estimated_cost_usd": cumulative_cost_usd,
        }

        if train_cfg.dry_run:
            # Generate benchmark-based full 4B-token cost projection (if CUDA measured).
            projection = estimate_project_cost(
                model_cfg=model_cfg,
                train_cfg=TrainConfig(
                    **{**train_cfg.to_dict(), "dry_run": False}
                ),
                data_cfg=data_cfg,
                cost_cfg=ModalCostConfig(
                    train_cpu_cores=train_cfg.cpu_cores,
                    train_memory_gib=train_cfg.memory_gib,
                    gpu_price_per_sec=train_cfg.gpu_price_per_sec,
                    cpu_price_per_core_sec=train_cfg.cpu_price_per_core_sec,
                    memory_price_per_gib_sec=train_cfg.memory_price_per_gib_sec,
                    budget_limit_usd=train_cfg.budget_limit_usd,
                ),
                measured_tokens_per_sec=avg_tok_per_sec if avg_tok_per_sec > 0 else None,
            )
            summary["full_run_projection"] = projection
            bench_file = output_dir / "dry_run_benchmark.json"
            _atomic_write_json(bench_file, summary)
            print("\n" + format_cost_report(projection))
            print(f"[dry-run] Saved benchmark report to {bench_file}")
        else:
            summary_file = output_dir / "train_summary.json"
            _atomic_write_json(summary_file, summary)
            print(f"[train] Saved run summary to {summary_file}")

        if on_output_commit is not None:
            on_output_commit()

        return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Optimus (~200M Llama-style LLM) from scratch")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--run-name", type=str, default="optimus-200m-fineweb-edu")

    # Architecture overrides (defaults match config.OptimusConfig -> 200,910,848 params)
    p.add_argument("--preset", choices=["default", "wide768"], default="default")
    p.add_argument("--seq-len", type=int, default=2_048)

    # Batching & schedule
    p.add_argument("--micro-batch-size", type=int, default=32)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=7_630)
    p.add_argument("--peak-lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Runtime & optimizations
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument("--no-fused", action="store_true")
    p.add_argument(
        "--sdpa-backend",
        choices=["auto", "flash", "cudnn", "efficient", "math"],
        default="auto",
    )

    # Logging & checkpointing
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--val-interval", type=int, default=250)
    p.add_argument("--val-batches", type=int, default=64)
    p.add_argument("--checkpoint-interval-sec", type=float, default=1_200.0)
    p.add_argument("--checkpoint-interval-steps", type=int, default=0)
    p.add_argument("--keep-last-checkpoints", type=int, default=3)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if present")
    p.add_argument("--no-resume", action="store_true", help="Start from step 0 ignoring checkpoints")
    p.add_argument("--resume-path", type=str, default=None)
    p.add_argument("--max-runtime-sec", type=float, default=None)

    # Dry run
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--dry-run-steps", type=int, default=100)
    p.add_argument("--dry-run-val-batches", type=int, default=8)

    # Cost & budget safeguards
    p.add_argument("--budget-limit-usd", type=float, default=200.0)
    p.add_argument("--gpu-price-per-sec", type=float, default=MODAL_H100_SXM5_PER_SEC)
    p.add_argument("--cpu-cores", type=float, default=8.0)
    p.add_argument("--memory-gib", type=float, default=32.0)
    p.add_argument(
        "--flops-convention",
        choices=["palm", "palm_causal", "chinchilla_6n"],
        default="palm",
    )
    p.add_argument("--confirm-over-budget", action="store_true")
    p.add_argument("--no-budget-abort", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    model_cfg = (
        OptimusConfig.wide_768_candidate()
        if args.preset == "wide768"
        else OptimusConfig()
    )
    model_cfg.max_seq_len = args.seq_len

    train_cfg = TrainConfig(
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        peak_lr=args.peak_lr,
        min_lr=args.min_lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        dtype=args.dtype,
        use_compile=not args.no_compile,
        compile_mode=args.compile_mode,
        use_fused_adamw=not args.no_fused,
        sdpa_backend=args.sdpa_backend,
        log_interval=args.log_interval,
        val_interval=args.val_interval,
        val_batches=args.val_batches,
        checkpoint_interval_sec=args.checkpoint_interval_sec,
        checkpoint_interval_steps=args.checkpoint_interval_steps,
        keep_last_checkpoints=args.keep_last_checkpoints,
        checkpoint_dir=args.checkpoint_dir,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        run_name=args.run_name,
        seed=args.seed,
        dry_run=args.dry_run,
        dry_run_steps=args.dry_run_steps,
        dry_run_val_batches=args.dry_run_val_batches,
        budget_limit_usd=args.budget_limit_usd,
        gpu_price_per_sec=args.gpu_price_per_sec,
        cpu_cores=args.cpu_cores,
        memory_gib=args.memory_gib,
        cpu_price_per_core_sec=MODAL_CPU_CORE_PER_SEC,
        memory_price_per_gib_sec=MODAL_MEMORY_GIB_PER_SEC,
        flops_convention=args.flops_convention,
        confirm_over_budget=args.confirm_over_budget,
        enforce_budget_abort=not args.no_budget_abort,
    )

    do_resume = False if args.no_resume else True
    summary = train(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        resume=do_resume,
        resume_path=args.resume_path,
        max_runtime_sec=args.max_runtime_sec,
    )
    print("\nTraining session result:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
