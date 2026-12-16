"""Configuration and analytical calculators for Optimus (~200M Llama-style LLM).

Single source of truth for:
- Model architecture hyperparameters and exact parameter accounting
- Dataset preparation targets and shard format
- Training hyperparameters, batch math, and optimizer schedule
- Modal infrastructure sizing and official per-second pricing
- FLOPs conventions and budget safeguard calculations

Run directly to print the full architecture, parameter breakdown, training
token math, and conservative Modal cost projection:

    python config.py
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple


# ---------------------------------------------------------------------------
# Modal pricing constants (USD, official modal.com/pricing on-demand rates).
# Verified against https://modal.com/pricing (Dec 2026). Override via CLI or
# environment variables if Modal updates list prices.
# ---------------------------------------------------------------------------
MODAL_H100_SXM5_PER_SEC: float = 0.001192      # ~$4.2912 / hr
MODAL_CPU_CORE_PER_SEC: float = 0.0000131      # per physical core (2 vCPUs)
MODAL_MEMORY_GIB_PER_SEC: float = 0.00000222   # per GiB RAM
MODAL_VOLUME_GIB_MONTH: float = 0.09           # after free tier (1 TiB/mo free)

# NVIDIA H100 SXM5 80GB dense BF16 Tensor Core peak FLOP/s.
# NOTE: NVIDIA's datasheet quotes 1,978.9 TFLOPS WITH 2:4 structured sparsity.
# Dense pretraining does NOT use 2:4 sparsity; MFU must be computed against
# dense peak (989.4 TFLOPS = 989.4e12 FLOP/s).
H100_SXM5_BF16_DENSE_FLOPS: float = 989.4e12


@dataclass
class OptimusConfig:
    """Architecture configuration for the Optimus decoder-only Transformer.

    Default architecture rationale (vs. initial 12L / d=768 candidate):
    - Keeping n_layers=12, d_model=768, n_heads=12, n_kv_heads=12, head_dim=64
      and adjusting only intermediate_size requires d_ff=4864 (d_ff/d=6.33x) to
      hit 201,408,000 params, creating an unusually wide MLP and heavier
      activation footprint.
    - Adjusting to d_model=1024, n_heads=16, n_kv_heads=16, head_dim=64,
      n_layers=12, intermediate_size=2688 yields 200,910,848 params (200.91M)
      with a textbook Llama SwiGLU ratio (d_ff/d = 2.625x ≈ 8/3) and clean
      128-aligned Tensor Core dimensions.
    - Both configurations use MHA (n_kv_heads == n_heads), exact GPT-2 vocab
      size (50,257), tied input/output embeddings, RMSNorm, split-half RoPE
      (matching Hugging Face LlamaRotaryEmbedding), and no linear biases.
    """

    model_name: str = "Optimus"
    vocab_size: int = 50_257
    max_seq_len: int = 2_048
    n_layers: int = 12
    d_model: int = 1_024
    n_heads: int = 16
    n_kv_heads: int = 16  # MHA when equal to n_heads; GQA when n_kv_heads < n_heads
    intermediate_size: int = 2_688  # SwiGLU hidden dim (21 * 128; ratio 2.625x)
    norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False
    dropout: float = 0.0
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even for RoPE"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.intermediate_size <= 0:
            raise ValueError(
                f"intermediate_size must be positive, got {self.intermediate_size}"
            )
        if not self.tie_word_embeddings:
            # Supported structurally, though Optimus defaults to tied embeddings.
            pass

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_rep(self) -> int:
        return self.n_heads // self.n_kv_heads

    @property
    def attention_type(self) -> str:
        if self.n_kv_heads == self.n_heads:
            return "MHA"
        if self.n_kv_heads == 1:
            return "MQA"
        return f"GQA ({self.n_heads}Q/{self.n_kv_heads}KV)"

    def parameter_breakdown(self) -> Dict[str, int]:
        """Analytically compute exact trainable parameter counts."""
        d = self.d_model
        hd = self.head_dim
        q_dim = self.n_heads * hd
        kv_dim = self.n_kv_heads * hd

        tok_emb = self.vocab_size * d
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * d

        attn_proj_per_layer = (
            q_dim * d         # q_proj
            + kv_dim * d      # k_proj
            + kv_dim * d      # v_proj
            + d * q_dim       # o_proj
        )
        attn_bias_per_layer = (q_dim + 2 * kv_dim + d) if self.attention_bias else 0

        mlp_proj_per_layer = 3 * d * self.intermediate_size  # gate, up, down
        mlp_bias_per_layer = (
            (2 * self.intermediate_size + d) if self.mlp_bias else 0
        )

        norms_per_layer = 2 * d  # input_layernorm + post_attention_layernorm
        final_norm = d

        attn_total = self.n_layers * (attn_proj_per_layer + attn_bias_per_layer)
        mlp_total = self.n_layers * (mlp_proj_per_layer + mlp_bias_per_layer)
        norms_total = self.n_layers * norms_per_layer + final_norm
        total = tok_emb + lm_head + attn_total + mlp_total + norms_total

        return {
            "tok_embeddings": tok_emb,
            "lm_head_untied": lm_head,
            "attention": attn_total,
            "mlp_swiglu": mlp_total,
            "rmsnorm": norms_total,
            "non_embedding": total - tok_emb - lm_head,
            "total": total,
        }

    def flops_per_token(self, seq_len: int | None = None, convention: str = "palm") -> float:
        """Compute theoretical forward+backward FLOPs per token.

        Conventions:
        - "palm" (default, PaLM Appendix B / Megatron-LM):
              6 * N_total + 12 * n_layers * d_model * seq_len
          where N_total counts tied embeddings once (because lm_head executes
          2*V*d forward and 4*V*d backward FLOPs = 6*V*d per token) and
          12 * L * d * S covers full attention QK^T + AV matmuls (4*L*d*S fwd +
          8*L*d*S bwd). Note: causal masking halves non-masked attention FLOPs.
        - "palm_causal":
              6 * N_total + 6 * n_layers * d_model * seq_len
          adjusts the attention term for causal masking (exact lower-triangular
          work).
        - "chinchilla_6n":
              6 * N_total
          simple rule-of-thumb ignoring quadratic attention.
        """
        s = self.max_seq_len if seq_len is None else seq_len
        n_total = self.parameter_breakdown()["total"]
        base = 6.0 * n_total
        if convention == "chinchilla_6n":
            return base
        attn_term = 12.0 * self.n_layers * self.d_model * s
        if convention == "palm_causal":
            return base + 0.5 * attn_term
        if convention == "palm":
            return base + attn_term
        raise ValueError(f"Unknown FLOPs convention: {convention!r}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OptimusConfig":
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def wide_768_candidate(cls) -> "OptimusConfig":
        """Alternative candidate keeping d_model=768, n_heads=12, d_ff=4864 (201.41M)."""
        return cls(
            model_name="Optimus-768w",
            n_layers=12,
            d_model=768,
            n_heads=12,
            n_kv_heads=12,
            intermediate_size=4_864,
        )


@dataclass
class DataConfig:
    """Dataset preparation and shard layout configuration."""

    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    dataset_config: str = "sample-10BT"
    dataset_split: str = "train"
    tokenizer_name: str = "gpt2"
    vocab_size: int = 50_257
    eos_token_id: int = 50_256
    target_train_tokens: int = 4_000_000_000
    target_val_tokens: int = 50_000_000
    train_shard_tokens: int = 100_000_000  # 200 MB per uint16 shard -> 40 train shards
    val_shard_tokens: int = 25_000_000     # 50 MB per uint16 shard -> 2 val shards
    val_bucket_mod: int = 10_000
    val_bucket_threshold: int = 150        # 1.50% (> 50M / 4.05B = 1.235%) ensures full val split
    min_doc_chars: int = 10
    max_doc_chars: int = 2_000_000
    data_dir: str = "data"
    hash_salt: str = "optimus-v1-doc-split"

    @property
    def total_target_tokens(self) -> int:
        return self.target_train_tokens + self.target_val_tokens

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    """Training loop, optimization, checkpointing, and budget configuration."""

    # Batching and schedule
    seq_len: int = 2_048
    micro_batch_size: int = 32         # 32 * 2048 = 65,536 tokens / microbatch
    grad_accum_steps: int = 8          # 8 * 65,536 = 524,288 tokens / optimizer step
    target_train_tokens: int = 4_000_000_000
    max_steps: int = 7_630             # 7,630 * 524,288 = 4,000,317,440 tokens

    # Optimizer (AdamW fused on CUDA)
    peak_lr: float = 6e-4              # Recommended range: 6e-4 to 1e-3
    min_lr: float = 6e-5               # 10% of peak_lr
    warmup_ratio: float = 0.05         # 5% linear warmup (~382 steps)
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.1          # Applied to 2D+ tensors only
    grad_clip: float = 1.0

    # Precision and runtime optimization
    dtype: str = "bfloat16"
    use_compile: bool = True
    compile_mode: str = "default"
    use_fused_adamw: bool = True
    sdpa_backend: str = "auto"         # auto | flash | cudnn | efficient | math

    # Logging, validation, and checkpointing
    log_interval: int = 10
    val_interval: int = 250
    val_batches: int = 64              # 64 * mbs * seq_len deterministic val window (~4.19M @ mbs=32)
    checkpoint_interval_sec: float = 1_200.0  # Save every 20 minutes wall-clock
    checkpoint_interval_steps: int = 0        # Optional step-based override (0 = disabled)
    keep_last_checkpoints: int = 3
    checkpoint_dir: str = "checkpoints"
    data_dir: str = "data"
    output_dir: str = "outputs"
    run_name: str = "optimus-200m-fineweb-edu"
    seed: int = 1337
    graceful_shutdown_margin_sec: float = 600.0  # Stop 10 min before Modal timeout

    # Dry-run parameters
    dry_run: bool = False
    dry_run_steps: int = 100
    dry_run_val_batches: int = 8

    # Cost and budget safeguards
    budget_limit_usd: float = 200.0
    gpu_price_per_sec: float = MODAL_H100_SXM5_PER_SEC
    cpu_cores: float = 8.0
    memory_gib: float = 32.0
    cpu_price_per_core_sec: float = MODAL_CPU_CORE_PER_SEC
    memory_price_per_gib_sec: float = MODAL_MEMORY_GIB_PER_SEC
    peak_tflops_bf16_dense: float = H100_SXM5_BF16_DENSE_FLOPS / 1e12
    flops_convention: str = "palm"     # palm | palm_causal | chinchilla_6n
    enforce_budget_abort: bool = True
    confirm_over_budget: bool = False

    def __post_init__(self) -> None:
        if not (1e-6 <= self.peak_lr <= 1e-2):
            raise ValueError(f"peak_lr ({self.peak_lr}) looks invalid")
        if self.min_lr < 0 or self.min_lr > self.peak_lr:
            raise ValueError(
                f"min_lr ({self.min_lr}) must satisfy 0 <= min_lr <= peak_lr ({self.peak_lr})"
            )
        if not (0.0 <= self.warmup_ratio < 0.5):
            raise ValueError(f"warmup_ratio ({self.warmup_ratio}) must be in [0, 0.5)")
        if self.micro_batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("micro_batch_size and grad_accum_steps must be positive")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError(f"Unsupported dtype: {self.dtype!r}")

    @property
    def tokens_per_microbatch(self) -> int:
        return self.micro_batch_size * self.seq_len

    @property
    def global_batch_tokens(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    @property
    def planned_total_tokens(self) -> int:
        return self.max_steps * self.global_batch_tokens

    @property
    def warmup_steps(self) -> int:
        steps = self.dry_run_steps if self.dry_run else self.max_steps
        return max(1, int(round(steps * self.warmup_ratio)))

    @property
    def container_cost_per_sec(self) -> float:
        return (
            self.gpu_price_per_sec
            + self.cpu_cores * self.cpu_price_per_core_sec
            + self.memory_gib * self.memory_price_per_gib_sec
        )

    @property
    def container_cost_per_hour(self) -> float:
        return self.container_cost_per_sec * 3_600.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class ModalCostConfig:
    """Pricing inputs and assumptions for full-project budget estimation."""

    prep_cpu_cores: float = 8.0
    prep_memory_gib: float = 32.0
    prep_estimated_hours: float = 1.0
    train_cpu_cores: float = 8.0
    train_memory_gib: float = 32.0
    eval_estimated_hours: float = 0.25
    gpu_price_per_sec: float = MODAL_H100_SXM5_PER_SEC
    cpu_price_per_core_sec: float = MODAL_CPU_CORE_PER_SEC
    memory_price_per_gib_sec: float = MODAL_MEMORY_GIB_PER_SEC
    volume_price_gib_month: float = MODAL_VOLUME_GIB_MONTH
    budget_limit_usd: float = 200.0
    safety_factor: float = 1.25  # Extra headroom for compile/val/checkpoints/retries


def estimate_project_cost(
    model_cfg: OptimusConfig | None = None,
    train_cfg: TrainConfig | None = None,
    data_cfg: DataConfig | None = None,
    cost_cfg: ModalCostConfig | None = None,
    assumed_mfu: float = 0.40,
    measured_tokens_per_sec: float | None = None,
) -> Dict[str, Any]:
    """Estimate end-to-end project duration, storage, and Modal USD cost."""
    m = model_cfg or OptimusConfig()
    t = train_cfg or TrainConfig()
    d = data_cfg or DataConfig()
    c = cost_cfg or ModalCostConfig()

    total_tokens = t.planned_total_tokens
    flops_tok = m.flops_per_token(t.seq_len, convention=t.flops_convention)
    total_flops = flops_tok * total_tokens

    if measured_tokens_per_sec is not None and measured_tokens_per_sec > 0:
        tok_per_sec = measured_tokens_per_sec
        achieved_mfu = (tok_per_sec * flops_tok) / H100_SXM5_BF16_DENSE_FLOPS
        basis = "measured_throughput"
    else:
        achieved_mfu = assumed_mfu
        tok_per_sec = (H100_SXM5_BF16_DENSE_FLOPS * assumed_mfu) / flops_tok
        basis = f"assumed_{int(assumed_mfu * 100)}pct_mfu"

    raw_train_hours = (total_tokens / tok_per_sec) / 3_600.0
    buffered_train_hours = raw_train_hours * c.safety_factor

    train_rate_hr = (
        c.gpu_price_per_sec
        + c.train_cpu_cores * c.cpu_price_per_core_sec
        + c.train_memory_gib * c.memory_price_per_gib_sec
    ) * 3_600.0
    gpu_only_cost = buffered_train_hours * c.gpu_price_per_sec * 3_600.0
    train_total_cost = buffered_train_hours * train_rate_hr

    prep_rate_hr = (
        c.prep_cpu_cores * c.cpu_price_per_core_sec
        + c.prep_memory_gib * c.memory_price_per_gib_sec
    ) * 3_600.0
    prep_cost = c.prep_estimated_hours * prep_rate_hr

    eval_cost = c.eval_estimated_hours * train_rate_hr

    # Storage requirements (1 byte = 10^-9 GB vs 2^-30 GiB; report GiB conservatively)
    n_params = m.parameter_breakdown()["total"]
    data_gib = (d.total_target_tokens * 2) / (1024 ** 3)  # uint16 = 2 bytes/token
    single_ckpt_gib = (n_params * 16) / (1024 ** 3)  # fp32 weights + grad + m + v (~16 B/param)
    kept_ckpts = t.keep_last_checkpoints + 1  # last N + best
    ckpt_gib = single_ckpt_gib * kept_ckpts
    output_gib = ((n_params * 2) + (n_params * 4)) / (1024 ** 3) + 0.5  # BF16 HF + FP32 + logs
    total_storage_gib = data_gib + ckpt_gib + output_gib
    # Modal includes 1 TiB/month free on Starter/Team; also report gross list rate.
    storage_list_cost_monthly = total_storage_gib * c.volume_price_gib_month
    storage_billable_cost = 0.0 if total_storage_gib <= 1024.0 else (
        (total_storage_gib - 1024.0) * c.volume_price_gib_month
    )

    total_cost_usd = train_total_cost + prep_cost + eval_cost + storage_billable_cost
    return {
        "basis": basis,
        "flops_convention": t.flops_convention,
        "flops_per_token": flops_tok,
        "total_flops": total_flops,
        "planned_tokens": total_tokens,
        "estimated_tokens_per_sec": tok_per_sec,
        "estimated_mfu": achieved_mfu,
        "raw_h100_hours": raw_train_hours,
        "buffered_h100_hours": buffered_train_hours,
        "safety_factor": c.safety_factor,
        "h100_gpu_rate_per_hour": c.gpu_price_per_sec * 3_600.0,
        "train_container_rate_per_hour": train_rate_hr,
        "estimated_h100_gpu_only_cost_usd": gpu_only_cost,
        "estimated_train_total_cost_usd": train_total_cost,
        "estimated_prep_cost_usd": prep_cost,
        "estimated_eval_cost_usd": eval_cost,
        "storage_data_gib": data_gib,
        "storage_single_checkpoint_gib": single_ckpt_gib,
        "storage_checkpoints_gib": ckpt_gib,
        "storage_outputs_gib": output_gib,
        "storage_total_gib": total_storage_gib,
        "storage_list_monthly_usd": storage_list_cost_monthly,
        "storage_billable_monthly_usd": storage_billable_cost,
        "total_estimated_cost_usd": total_cost_usd,
        "budget_limit_usd": c.budget_limit_usd,
        "within_budget": total_cost_usd <= c.budget_limit_usd,
    }


def format_cost_report(estimate: Dict[str, Any]) -> str:
    """Format an estimate dictionary into a readable multi-line report."""
    lines = [
        f"=== Optimus Cost Projection ({estimate['basis']}) ===",
        f"  FLOPs convention          : {estimate['flops_convention']}",
        f"  FLOPs / token             : {estimate['flops_per_token'] / 1e9:.4f} GFLOP",
        f"  Planned tokens            : {estimate['planned_tokens']:,}",
        f"  Projected throughput      : {estimate['estimated_tokens_per_sec']:,.0f} tok/s",
        f"  MFU (vs 989.4 TF dense)   : {estimate['estimated_mfu'] * 100:.2f}%",
        f"  Raw H100 hours            : {estimate['raw_h100_hours']:.2f} h",
        f"  Buffered H100 hrs ({estimate['safety_factor']:.2f}x) : {estimate['buffered_h100_hours']:.2f} h",
        f"  H100 GPU-only rate / cost : ${estimate['h100_gpu_rate_per_hour']:.4f}/h -> ${estimate['estimated_h100_gpu_only_cost_usd']:.2f}",
        f"  Train total (GPU+CPU+RAM) : ${estimate['train_container_rate_per_hour']:.4f}/h -> ${estimate['estimated_train_total_cost_usd']:.2f}",
        f"  CPU data prep estimate    : ${estimate['estimated_prep_cost_usd']:.2f}",
        f"  Eval + HF export estimate : ${estimate['estimated_eval_cost_usd']:.2f}",
        f"  Storage (data/ckpt/out)   : {estimate['storage_data_gib']:.2f} / {estimate['storage_checkpoints_gib']:.2f} / {estimate['storage_outputs_gib']:.2f} GiB = {estimate['storage_total_gib']:.2f} GiB",
        f"  Storage monthly (net/list): ${estimate['storage_billable_monthly_usd']:.2f} (1 TiB free) / ${estimate['storage_list_monthly_usd']:.2f} list",
        f"  TOTAL ESTIMATED COST      : ${estimate['total_estimated_cost_usd']:.2f} (budget: ${estimate['budget_limit_usd']:.2f})",
        f"  Budget status             : {'WITHIN BUDGET' if estimate['within_budget'] else 'OVER BUDGET - WARNING'}",
    ]
    return "\n".join(lines)


def check_step_token_alignment(train_cfg: TrainConfig) -> Tuple[int, int, float]:
    """Return (planned_tokens, delta_vs_target, coverage_ratio)."""
    planned = train_cfg.planned_total_tokens
    delta = planned - train_cfg.target_train_tokens
    ratio = planned / train_cfg.target_train_tokens
    return planned, delta, ratio


def save_json(data: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    model_cfg = OptimusConfig()
    alt_cfg = OptimusConfig.wide_768_candidate()
    data_cfg = DataConfig()
    train_cfg = TrainConfig()

    print(f"Model: {model_cfg.model_name} ({model_cfg.attention_type})")
    print(json.dumps(model_cfg.to_dict(), indent=2))
    print("\nExact Parameter Breakdown (Default Optimus):")
    pb = model_cfg.parameter_breakdown()
    for k, v in pb.items():
        pct = 100.0 * v / pb["total"] if k != "non_embedding" else 100.0 * v / pb["total"]
        print(f"  {k:18s}: {v:>12,} ({pct:5.2f}%)")

    in_target = 195_000_000 <= pb["total"] <= 210_000_000
    print(f"  In target [195M, 210M]? {in_target}")

    alt_pb = alt_cfg.parameter_breakdown()
    print(
        f"\nAlternative 12L/768w (d_ff={alt_cfg.intermediate_size}): "
        f"{alt_pb['total']:,} params (d_ff/d={alt_cfg.intermediate_size / alt_cfg.d_model:.2f}x)"
    )

    planned, delta, ratio = check_step_token_alignment(train_cfg)
    print("\nTraining Batch & Step Alignment:")
    print(f"  seq_len              : {train_cfg.seq_len:,}")
    print(f"  micro_batch_size     : {train_cfg.micro_batch_size} ({train_cfg.tokens_per_microbatch:,} tok)")
    print(f"  grad_accum_steps     : {train_cfg.grad_accum_steps}")
    print(f"  global_batch_tokens  : {train_cfg.global_batch_tokens:,}")
    print(f"  max_steps            : {train_cfg.max_steps:,}")
    print(f"  warmup_steps (5%)    : {train_cfg.warmup_steps:,}")
    print(f"  target_train_tokens  : {train_cfg.target_train_tokens:,}")
    print(f"  planned_total_tokens : {planned:,} (delta={delta:+,}, ratio={ratio:.6f}x)")
    print(f"  target_val_tokens    : {data_cfg.target_val_tokens:,}")
    print(f"  total_dataset_tokens : {data_cfg.total_target_tokens:,}")

    print()
    print(format_cost_report(estimate_project_cost(model_cfg, train_cfg, data_cfg, assumed_mfu=0.40)))
    print()
    print(format_cost_report(estimate_project_cost(model_cfg, train_cfg, data_cfg, assumed_mfu=0.30)))
