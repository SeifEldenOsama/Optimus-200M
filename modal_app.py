"""Modal cloud deployment for pretraining Optimus (~200M) on NVIDIA H100 SXM5.

Architecture:
- Persistent Modal Volumes:
    * optimus-data        -> mounted at /data        (uint16 shards + metadata)
    * optimus-checkpoints -> mounted at /checkpoints (atomic training checkpoints)
    * optimus-outputs     -> mounted at /outputs     (metrics, samples, HF export)
  Keeping /data separate from /checkpoints prevents open np.memmap file handles
  on /data from blocking ckpt_vol.commit() or ckpt_vol.reload().
- Function A (prepare_data_remote): CPU-only, 8 cores, 32 GiB RAM, writes directly
  to /data and commits completed shards incrementally.
- Function B (train_remote): NVIDIA H100 SXM5 80GB ('H100!'), timeout=86,400s,
  retries=3, no region pinning, automatic checkpoint recovery and graceful
  wall-clock shutdown before Modal timeout.
- Function C (evaluate_remote): Evaluates validation perplexity, generates 10
  prompt samples, and exports verified Hugging Face LlamaForCausalLM artifacts.

CLI Commands:
    modal run modal_app.py::cost_estimate
    modal run modal_app.py::prepare_data
    modal run modal_app.py::dry_run
    modal run modal_app.py::train
    modal run modal_app.py::resume
    modal run modal_app.py::evaluate

Importing this module has zero runtime or billing side effects.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import modal

from config import (
    DataConfig,
    MODAL_CPU_CORE_PER_SEC,
    MODAL_H100_SXM5_PER_SEC,
    MODAL_MEMORY_GIB_PER_SEC,
    ModalCostConfig,
    OptimusConfig,
    TrainConfig,
    estimate_project_cost,
    format_cost_report,
)

APP_NAME = "optimus-200m"
LOCAL_REPO_DIR = Path(__file__).resolve().parent
REMOTE_REPO_DIR = "/root/optimus"

DATA_MOUNT = "/data"
CKPT_MOUNT = "/checkpoints"
OUTPUT_MOUNT = "/outputs"

app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name("optimus-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("optimus-checkpoints", create_if_missing=True)
out_vol = modal.Volume.from_name("optimus-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "numpy>=1.26.4,<2.2",
        "tiktoken>=0.8.0",
        "datasets>=3.0.0,<4.0.0",
        "huggingface_hub>=0.26.0",
        "hf-transfer>=0.1.8",
        "pyarrow>=17.0.0",
        "transformers>=4.46.0,<5.0.0",
        "safetensors>=0.4.5",
        "tqdm>=4.66.0",
        "pytest>=8.0.0",
    )
    .env(
        {
            "PYTHONPATH": REMOTE_REPO_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        LOCAL_REPO_DIR,
        remote_path=REMOTE_REPO_DIR,
        ignore=[
            "checkpoints",
            "checkpoints/**",
            "data",
            "data/**",
            "outputs",
            "outputs/**",
            "__pycache__",
            "**/__pycache__",
            "*.pt",
            "*.pth",
            "*.bin",
            "*.safetensors",
            "*.tmp",
            ".git",
            ".git/**",
            ".pytest_cache",
            ".pytest_cache/**",
        ],
    )
)


# ---------------------------------------------------------------------------
# Function A: CPU-only streaming dataset preparation
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=8.0,
    memory=32_768,
    timeout=21_600,
    retries=modal.Retries(
        max_retries=2,
        backoff_coefficient=2.0,
        initial_delay=10.0,
    ),
    volumes={DATA_MOUNT: data_vol},
)
def prepare_data_remote(
    train_tokens: int = 4_000_000_000,
    val_tokens: int = 50_000_000,
    data_subdir: str = "",
    source: str = "hf",
    resume: bool = True,
    verify_only: bool = False,
    num_threads: int = 8,
    encode_batch_size: int = 512,
) -> Dict[str, Any]:
    """Stream FineWeb-Edu sample-10BT on CPU and commit uint16 shards to /data."""
    import sys

    if REMOTE_REPO_DIR not in sys.path:
        sys.path.insert(0, REMOTE_REPO_DIR)

    from prepare_data import prepare_dataset, verify_dataset_shards

    data_vol.reload()
    target_dir = Path(DATA_MOUNT) / data_subdir if data_subdir else Path(DATA_MOUNT)

    if verify_only:
        report = verify_dataset_shards(
            target_dir, check_sha256=True, sample_token_range_check=True
        )
        print(json.dumps(report, indent=2))
        return report

    cfg = DataConfig(
        target_train_tokens=train_tokens,
        target_val_tokens=val_tokens,
        train_shard_tokens=min(100_000_000, train_tokens),
        val_shard_tokens=min(25_000_000, val_tokens),
        data_dir=str(target_dir),
    )
    metadata = prepare_dataset(
        cfg=cfg,
        source=source,
        tokenizer_backend="tiktoken",
        num_threads=num_threads,
        encode_batch_size=encode_batch_size,
        resume=resume,
        on_commit=data_vol.commit,
    )
    data_vol.commit()
    return metadata


# ---------------------------------------------------------------------------
# Function B: NVIDIA H100 SXM5 80GB Training
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="H100!",
    cpu=8.0,
    memory=32_768,
    timeout=86_400,
    retries=modal.Retries(
        max_retries=3,
        backoff_coefficient=2.0,
        initial_delay=10.0,
    ),
    volumes={
        DATA_MOUNT: data_vol,
        CKPT_MOUNT: ckpt_vol,
        OUTPUT_MOUNT: out_vol,
    },
)
def train_remote(
    dry_run: bool = False,
    dry_run_steps: int = 100,
    data_subdir: str = "",
    preset: str = "default",
    micro_batch_size: int = 32,
    grad_accum_steps: int = 8,
    max_steps: int = 7_630,
    peak_lr: float = 6e-4,
    min_lr: float = 6e-5,
    warmup_ratio: float = 0.05,
    use_compile: bool = True,
    checkpoint_interval_sec: float = 1_200.0,
    resume: bool = True,
    resume_path: Optional[str] = None,
    budget_limit_usd: float = 200.0,
    confirm_over_budget: bool = False,
    seed: int = 1337,
) -> Dict[str, Any]:
    """Pretrain Optimus on H100 SXM5 80GB with automatic checkpoint recovery."""
    import sys

    if REMOTE_REPO_DIR not in sys.path:
        sys.path.insert(0, REMOTE_REPO_DIR)

    from train import train

    # Reload latest volume snapshots at container start.
    data_vol.reload()
    ckpt_vol.reload()
    out_vol.reload()

    model_cfg = (
        OptimusConfig.wide_768_candidate() if preset == "wide768" else OptimusConfig()
    )
    resolved_data_dir = (
        str(Path(DATA_MOUNT) / data_subdir) if data_subdir else DATA_MOUNT
    )

    train_cfg = TrainConfig(
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        max_steps=max_steps,
        peak_lr=peak_lr,
        min_lr=min_lr,
        warmup_ratio=warmup_ratio,
        use_compile=use_compile,
        checkpoint_interval_sec=checkpoint_interval_sec,
        checkpoint_dir=CKPT_MOUNT,
        data_dir=resolved_data_dir,
        output_dir=OUTPUT_MOUNT,
        dry_run=dry_run,
        dry_run_steps=dry_run_steps,
        budget_limit_usd=budget_limit_usd,
        confirm_over_budget=confirm_over_budget,
        cpu_cores=8.0,
        memory_gib=32.0,
        gpu_price_per_sec=MODAL_H100_SXM5_PER_SEC,
        cpu_price_per_core_sec=MODAL_CPU_CORE_PER_SEC,
        memory_price_per_gib_sec=MODAL_MEMORY_GIB_PER_SEC,
        seed=seed,
    )

    result = train(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        resume=resume,
        resume_path=resume_path,
        max_runtime_sec=86_400.0,
        on_checkpoint_commit=ckpt_vol.commit,
        on_output_commit=out_vol.commit,
    )

    ckpt_vol.commit()
    out_vol.commit()
    return result


# ---------------------------------------------------------------------------
# Function C: Evaluation & Hugging Face Export
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="H100!",
    cpu=4.0,
    memory=16_384,
    timeout=3_600,
    retries=modal.Retries(
        max_retries=1,
        backoff_coefficient=2.0,
        initial_delay=5.0,
    ),
    volumes={
        DATA_MOUNT: data_vol,
        CKPT_MOUNT: ckpt_vol,
        OUTPUT_MOUNT: out_vol,
    },
)
def evaluate_remote(
    checkpoint_path: Optional[str] = None,
    data_subdir: str = "",
    max_val_batches: int = 0,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    export_dtype: str = "bfloat16",
    skip_export: bool = False,
) -> Dict[str, Any]:
    """Evaluate perplexity, generate 10 samples, and export HF Llama format."""
    import sys

    if REMOTE_REPO_DIR not in sys.path:
        sys.path.insert(0, REMOTE_REPO_DIR)

    from eval import evaluate_and_export

    data_vol.reload()
    ckpt_vol.reload()
    out_vol.reload()

    resolved_data_dir = (
        str(Path(DATA_MOUNT) / data_subdir) if data_subdir else DATA_MOUNT
    )

    report = evaluate_and_export(
        checkpoint_path=checkpoint_path,
        checkpoint_dir=CKPT_MOUNT,
        data_dir=resolved_data_dir,
        output_dir=OUTPUT_MOUNT,
        export_dir=str(Path(OUTPUT_MOUNT) / "hf_optimus_200m"),
        batch_size=16,
        max_val_batches=max_val_batches,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        export_dtype=export_dtype,
        tokenizer_backend="tiktoken",
        skip_val=False,
        skip_export=skip_export,
    )
    out_vol.commit()
    return report


# ---------------------------------------------------------------------------
# Function D: Supervised Fine-Tuning (Instruct) - non-destructive to pretrain
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="H100!",
    cpu=8.0,
    memory=32_768,
    timeout=14_400,
    retries=modal.Retries(
        max_retries=1,
        backoff_coefficient=2.0,
        initial_delay=5.0,
    ),
    volumes={
        CKPT_MOUNT: ckpt_vol,
        OUTPUT_MOUNT: out_vol,
    },
)
def sft_remote(
    base_model: str = "auto",
    dataset_name: str = "HuggingFaceTB/smoltalk",
    dataset_config: str = "all",
    max_samples: int = 50_000,
    val_samples: int = 1_000,
    include_everyday: bool = True,
    everyday_repeat: int = 3,
    epochs: int = 2,
    max_steps: int = 0,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 8,
    learning_rate: float = 3e-5,
    min_lr: float = 3e-6,
    max_seq_len: int = 2_048,
    export_dtype: str = "bfloat16",
    seed: int = 42,
) -> Dict[str, Any]:
    """Fine-tune pretrained Optimus-200M into an Instruct model on Modal."""
    import sys

    if REMOTE_REPO_DIR not in sys.path:
        sys.path.insert(0, REMOTE_REPO_DIR)

    from sft import SFTConfig, run_sft

    ckpt_vol.reload()
    out_vol.reload()

    resolved_base = base_model
    if resolved_base == "auto":
        hf_pretrained_dir = Path(OUTPUT_MOUNT) / "hf_optimus_200m"
        final_pt = Path(CKPT_MOUNT) / "ckpt_step_0007630.pt"
        if (hf_pretrained_dir / "config.json").exists():
            resolved_base = str(hf_pretrained_dir)
        elif final_pt.exists():
            resolved_base = str(final_pt)
        else:
            resolved_base = "SeifElden2342532/optimus-200m"

    ds_cfg = None if dataset_config.lower() in {"", "none"} else dataset_config
    if dataset_name == "yahma/alpaca-cleaned" and dataset_config == "all":
        ds_cfg = None

    def _commit_sft() -> None:
        ckpt_vol.commit()
        out_vol.commit()

    cfg = SFTConfig(
        base_model=resolved_base,
        dataset_name=dataset_name,
        dataset_config=ds_cfg,
        max_samples=max_samples,
        val_samples=val_samples,
        max_seq_len=max_seq_len,
        include_everyday=include_everyday,
        everyday_repeat=everyday_repeat,
        epochs=epochs,
        max_steps=max_steps,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        learning_rate=learning_rate,
        min_lr=min_lr,
        checkpoint_dir=str(Path(CKPT_MOUNT) / "sft"),
        output_dir=str(Path(OUTPUT_MOUNT) / "sft"),
        export_dir=str(Path(OUTPUT_MOUNT) / "hf_optimus_200m_instruct"),
        export_dtype=export_dtype,
        seed=seed,
    )
    report = run_sft(cfg, on_commit=_commit_sft)
    _commit_sft()
    return report


# ---------------------------------------------------------------------------
# Local CLI entrypoints (safe, explicit actions)
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def cost_estimate(
    assumed_mfu: float = 0.40,
    measured_tps: float = 0.0,
    budget_limit_usd: float = 200.0,
) -> None:
    """Print local Modal cost projection without spawning any cloud job."""
    m_cfg = OptimusConfig()
    t_cfg = TrainConfig(budget_limit_usd=budget_limit_usd)
    d_cfg = DataConfig()
    c_cfg = ModalCostConfig(budget_limit_usd=budget_limit_usd)
    est = estimate_project_cost(
        model_cfg=m_cfg,
        train_cfg=t_cfg,
        data_cfg=d_cfg,
        cost_cfg=c_cfg,
        assumed_mfu=assumed_mfu,
        measured_tokens_per_sec=measured_tps if measured_tps > 0 else None,
    )
    print(format_cost_report(est))


@app.local_entrypoint()
def prepare_data(
    train_tokens: int = 4_000_000_000,
    val_tokens: int = 50_000_000,
    data_subdir: str = "",
    no_resume: bool = False,
    verify_only: bool = False,
) -> None:
    """Prepare FineWeb-Edu shards directly onto Modal Volume /data."""
    res = prepare_data_remote.remote(
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        data_subdir=data_subdir,
        resume=not no_resume,
        verify_only=verify_only,
    )
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def dry_run(
    steps: int = 100,
    prepare_subset: bool = True,
    subset_train_tokens: int = 10_000_000,
    subset_val_tokens: int = 1_000_000,
    micro_batch_size: int = 32,
    grad_accum_steps: int = 8,
) -> None:
    """Run controlled 100-step H100 dry run + benchmark cost projection."""
    dry_subdir = "dry_run"
    if prepare_subset:
        print(
            f"[modal] Preparing dry-run subset ({subset_train_tokens:,} train / "
            f"{subset_val_tokens:,} val tokens) in /data/{dry_subdir}..."
        )
        prepare_data_remote.remote(
            train_tokens=subset_train_tokens,
            val_tokens=subset_val_tokens,
            data_subdir=dry_subdir,
            resume=True,
        )

    print(f"[modal] Launching {steps}-step H100 dry run...")
    summary = train_remote.remote(
        dry_run=True,
        dry_run_steps=steps,
        data_subdir=dry_subdir,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        resume=False,
    )
    print(json.dumps(summary, indent=2))


@app.local_entrypoint()
def train(
    peak_lr: float = 6e-4,
    min_lr: float = 6e-5,
    micro_batch_size: int = 32,
    grad_accum_steps: int = 8,
    max_steps: int = 7_630,
    budget_limit_usd: float = 200.0,
    confirm_over_budget: bool = False,
    no_resume: bool = False,
    no_compile: bool = False,
) -> None:
    """Launch full 4B-token pretraining on Modal H100 SXM5 80GB."""
    m_cfg = OptimusConfig()
    t_cfg = TrainConfig(
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        max_steps=max_steps,
        peak_lr=peak_lr,
        min_lr=min_lr,
        budget_limit_usd=budget_limit_usd,
        confirm_over_budget=confirm_over_budget,
    )
    est = estimate_project_cost(
        model_cfg=m_cfg,
        train_cfg=t_cfg,
        data_cfg=DataConfig(),
        cost_cfg=ModalCostConfig(budget_limit_usd=budget_limit_usd),
        assumed_mfu=0.30,
    )
    print(format_cost_report(est))
    if not est["within_budget"] and not confirm_over_budget:
        raise RuntimeError(
            f"Aborted BEFORE launching H100 job: projected cost "
            f"${est['total_estimated_cost_usd']:.2f} > budget ${budget_limit_usd:.2f}. "
            "Pass --confirm-over-budget to override."
        )

    summary = train_remote.remote(
        dry_run=False,
        data_subdir="",
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        max_steps=max_steps,
        peak_lr=peak_lr,
        min_lr=min_lr,
        use_compile=not no_compile,
        resume=not no_resume,
        budget_limit_usd=budget_limit_usd,
        confirm_over_budget=confirm_over_budget,
    )
    print(json.dumps(summary, indent=2))


@app.local_entrypoint()
def resume(
    budget_limit_usd: float = 200.0,
    confirm_over_budget: bool = False,
    resume_path: str = "",
) -> None:
    """Resume full pretraining from the latest checkpoint on Modal."""
    summary = train_remote.remote(
        dry_run=False,
        data_subdir="",
        resume=True,
        resume_path=resume_path if resume_path else None,
        budget_limit_usd=budget_limit_usd,
        confirm_over_budget=confirm_over_budget,
    )
    print(json.dumps(summary, indent=2))


@app.local_entrypoint()
def evaluate(
    checkpoint_path: str = "",
    data_subdir: str = "",
    max_val_batches: int = 0,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    export_dtype: str = "bfloat16",
    skip_export: bool = False,
) -> None:
    """Evaluate a checkpoint and export Hugging Face weights to /outputs."""
    report = evaluate_remote.remote(
        checkpoint_path=checkpoint_path if checkpoint_path else None,
        data_subdir=data_subdir,
        max_val_batches=max_val_batches,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        export_dtype=export_dtype,
        skip_export=skip_export,
    )
    print(json.dumps(report, indent=2))


@app.local_entrypoint()
def sft(
    base_model: str = "auto",
    dataset_name: str = "HuggingFaceTB/smoltalk",
    dataset_config: str = "all",
    max_samples: int = 50_000,
    val_samples: int = 1_000,
    no_everyday: bool = False,
    everyday_repeat: int = 3,
    epochs: int = 2,
    max_steps: int = 0,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 8,
    learning_rate: float = 3e-5,
    min_lr: float = 3e-6,
    export_dtype: str = "bfloat16",
) -> None:
    """Fine-tune Optimus-200M into an Instruct model and save to /outputs/hf_optimus_200m_instruct."""
    report = sft_remote.remote(
        base_model=base_model,
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        max_samples=max_samples,
        val_samples=val_samples,
        include_everyday=not no_everyday,
        everyday_repeat=everyday_repeat,
        epochs=epochs,
        max_steps=max_steps,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        learning_rate=learning_rate,
        min_lr=min_lr,
        export_dtype=export_dtype,
    )
    print(json.dumps(report, indent=2))
