"""Optimus: Llama-style decoder-only Transformer implemented in pure PyTorch.

Architecture components:
- Pre-norm RMSNorm (FP32 variance accumulation, matching HF LlamaRMSNorm)
- Split-half Rotary Positional Embeddings (RoPE, matching HF LlamaRotaryEmbedding
  so weights transfer 1-to-1 to LlamaForCausalLM without Q/K permutation)
- Causal Multi-Head / Grouped-Query Self-Attention using
  torch.nn.functional.scaled_dot_product_attention (SDPA)
- SwiGLU Feed-Forward Network (gate_proj, up_proj, down_proj)
- Residual connections with depth-scaled output projection initialization
- Final RMSNorm
- Tied input token embeddings and output lm_head projection
- Cross-entropy next-token prediction loss
- KV-cached autoregressive generation with temperature, top-k, and top-p sampling

Run directly for full architectural, parameter-count, BF16 forward/backward,
gradient, and SDPA/CUDA compatibility verification:

    python model.py
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import OptimusConfig


# ---------------------------------------------------------------------------
# SDPA backend detection (honest runtime probing; never assumes FA-2)
# ---------------------------------------------------------------------------

def _has_sdpa_kernel_api() -> bool:
    return (
        hasattr(torch.nn, "attention")
        and hasattr(torch.nn.attention, "sdpa_kernel")
        and hasattr(torch.nn.attention, "SDPBackend")
    )


def _probe_single_backend(
    backend_enum: Any,
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    n_heads: int = 4,
    seq_len: int = 64,
) -> bool:
    """Test whether a specific SDPBackend actually executes fwd+bwd on this device."""
    q = torch.randn(1, n_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, n_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(1, n_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
    try:
        with torch.nn.attention.sdpa_kernel([backend_enum]):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
            out.sum().backward()
        return True
    except (RuntimeError, ValueError, TypeError):
        return False


def detect_sdpa_backend(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    preference: str = "auto",
) -> Tuple[List[Any], str]:
    """Select and verify the best supported SDPA backend for (device, dtype, head_dim).

    Returns (backends_list, human_readable_description).
    Does NOT assume SDPA automatically guarantees FlashAttention-2; it probes
    PyTorch's actual kernels at runtime and reports what passed.
    """
    if not _has_sdpa_kernel_api():
        return [], "default (PyTorch < 2.3 legacy SDPA API; backend not probed)"

    SDPBackend = torch.nn.attention.SDPBackend
    if device.type != "cuda" or not torch.cuda.is_available():
        return [SDPBackend.MATH], "MATH (CPU execution)"

    cap = torch.cuda.get_device_capability(device)
    gpu_name = torch.cuda.get_device_name(device)

    preference = preference.lower()
    if preference == "math":
        return [SDPBackend.MATH], f"MATH (forced; {gpu_name} sm_{cap[0]}{cap[1]})"

    if preference == "flash":
        candidates = [("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION)]
    elif preference == "cudnn":
        candidates = [("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION)]
    elif preference == "efficient":
        candidates = [("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION)]
    elif preference == "auto":
        # On Ampere/Hopper (SM 8.0 / 9.0), FlashAttention is prioritized; cuDNN
        # attention (SM 9.0+) is next, followed by memory-efficient, then math.
        candidates = [("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION)]
        if hasattr(SDPBackend, "CUDNN_ATTENTION"):
            candidates.append(("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION))
        candidates.extend(
            [
                ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
                ("MATH", SDPBackend.MATH),
            ]
        )
    else:
        raise ValueError(
            f"Unknown sdpa_backend preference {preference!r}; "
            "expected auto|flash|cudnn|efficient|math"
        )

    for name, backend in candidates:
        if _probe_single_backend(backend, device, dtype, head_dim):
            note = f"{name} (verified via probe on {gpu_name} sm_{cap[0]}{cap[1]}, {dtype}, hd={head_dim})"
            return [backend], note

    # If a specific forced backend failed, fall back transparently only for 'auto'.
    if preference != "auto":
        raise RuntimeError(
            f"Requested SDPA backend {preference!r} failed probe on {gpu_name} "
            f"sm_{cap[0]}{cap[1]} with dtype={dtype}, head_dim={head_dim}."
        )
    return [SDPBackend.MATH], f"MATH fallback ({gpu_name} sm_{cap[0]}{cap[1]})"


@contextlib.contextmanager
def sdpa_backend_context(backends: List[Any]) -> Iterator[None]:
    """Context manager selecting probed SDPBackend(s) when supported."""
    if backends and _has_sdpa_kernel_api():
        with torch.nn.attention.sdpa_kernel(backends):
            yield
    else:
        yield


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (matches HF LlamaRMSNorm)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_fp32 * torch.rsqrt(variance + self.eps)
        return self.weight * x_norm.to(input_dtype)


def precompute_rope_tables(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10_000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute split-half RoPE cosine and sine tables in float32.

    Shape: (max_seq_len, head_dim), matching Hugging Face LlamaRotaryEmbedding.
    """
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    emb = torch.cat((freqs, freqs), dim=-1)   # (max_seq_len, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input (HF split-half RoPE layout)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q and k.

    q: (B, n_heads, T, head_dim)
    k: (B, n_kv_heads, T, head_dim)
    cos, sin: (B, 1, T, head_dim) or (1, 1, T, head_dim) in float32
    """
    orig_dtype = q.dtype
    cos_b = cos.to(orig_dtype)
    sin_b = sin.to(orig_dtype)
    q_embed = (q * cos_b) + (rotate_half(q) * sin_b)
    k_embed = (k * cos_b) + (rotate_half(k) * sin_b)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads for Grouped-Query Attention (no-op for MHA)."""
    if n_rep == 1:
        return hidden_states
    batch, n_kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, n_kv_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(batch, n_kv_heads * n_rep, seq_len, head_dim)


class CausalSelfAttention(nn.Module):
    """Multi-head or grouped-query causal self-attention backed by SDPA."""

    def __init__(self, config: OptimusConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = config.n_rep
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(config.d_model, q_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.d_model, kv_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.d_model, kv_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(q_dim, config.d_model, bias=config.attention_bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present_kv = (k, v) if use_cache else None

        k_attn = repeat_kv(k, self.n_rep)
        v_attn = repeat_kv(v, self.n_rep)

        dropout_p = self.dropout if self.training else 0.0

        if past_kv is None:
            # Fast path for training and prefill: is_causal=True with attn_mask=None
            # enables FlashAttention / cuDNN FA kernels when supported.
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, dropout_p=dropout_p, is_causal=True
            )
        elif seq_len == 1:
            # Single-token autoregressive decode attends to all cached keys.
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, dropout_p=0.0, is_causal=False
            )
        else:
            # Multi-token continuation with KV cache.
            total_k = k_attn.size(2)
            past_len = total_k - seq_len
            q_idx = torch.arange(past_len, total_k, device=x.device).unsqueeze(1)
            k_idx = torch.arange(total_k, device=x.device).unsqueeze(0)
            causal_mask = k_idx <= q_idx  # bool mask: True = allowed
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=causal_mask, dropout_p=dropout_p, is_causal=False
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(attn_out), present_kv


class SwiGLUMLP(nn.Module):
    """Llama-style SwiGLU feed-forward network."""

    def __init__(self, config: OptimusConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.d_model, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.d_model, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm Llama-style decoder block."""

    def __init__(self, config: OptimusConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.self_attn = CausalSelfAttention(config)
        self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present_kv = self.self_attn(
            self.input_layernorm(x), cos, sin, past_kv=past_kv, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present_kv


class OptimusModel(nn.Module):
    """Optimus decoder-only Llama-style causal language model."""

    def __init__(self, config: OptimusConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Precompute non-persistent RoPE tables in float32.
        cos, sin = precompute_rope_tables(
            max_seq_len=config.max_seq_len,
            head_dim=config.head_dim,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Initialize all weights from scratch (random initialization, zero pretrained weights).
        self.apply(self._init_weights)
        self._apply_residual_scaling()

        # Tie input embeddings and output projection AFTER initialization so they
        # share one underlying Parameter tensor.
        if config.tie_word_embeddings:
            self.tie_weights()

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def _apply_residual_scaling(self) -> None:
        """Scale residual output projections by 1/sqrt(2 * n_layers) (GPT-2/Llama convention)."""
        scaled_std = self.config.initializer_range / math.sqrt(2.0 * self.config.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=scaled_std)

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

    def assert_weights_tied(self) -> None:
        if self.config.tie_word_embeddings:
            if self.lm_head.weight.data_ptr() != self.tok_embeddings.weight.data_ptr():
                raise RuntimeError("lm_head.weight and tok_embeddings.weight are NOT tied!")

    def _get_rope_slice(
        self,
        seq_len: int,
        position_ids: Optional[torch.Tensor],
        past_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if position_ids is None:
            end_pos = past_len + seq_len
            if end_pos > self.config.max_seq_len:
                raise ValueError(
                    f"Sequence length + past_len ({end_pos}) exceeds "
                    f"max_seq_len ({self.config.max_seq_len})"
                )
            cos = self.rope_cos[past_len:end_pos].unsqueeze(0).unsqueeze(0)  # (1, 1, T, hd)
            sin = self.rope_sin[past_len:end_pos].unsqueeze(0).unsqueeze(0)
        else:
            if int(position_ids.max().item()) >= self.config.max_seq_len:
                raise ValueError(
                    f"position_ids max exceeds max_seq_len ({self.config.max_seq_len})"
                )
            cos = self.rope_cos[position_ids].unsqueeze(1)  # (B, 1, T, hd)
            sin = self.rope_sin[position_ids].unsqueeze(1)
        return cos, sin

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        return_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]] | Tuple[
        Optional[torch.Tensor], Optional[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]
    ]:
        _, seq_len = input_ids.shape
        past_len = past_key_values[0][0].size(2) if past_key_values is not None else 0

        cos, sin = self._get_rope_slice(seq_len, position_ids, past_len)
        x = self.tok_embeddings(input_ids)

        new_kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            past_kv = past_key_values[idx] if past_key_values is not None else None
            x, present_kv = layer(x, cos, sin, past_kv=past_kv, use_cache=use_cache)
            if use_cache:
                assert present_kv is not None
                new_kv_cache.append(present_kv)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            # F.cross_entropy accumulates log-softmax in FP32 internally on CUDA
            # without materializing a full FP32 copy of (B, T, V) logits.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        out_logits = logits if return_logits else None
        if use_cache:
            return out_logits, loss, new_kv_cache
        return out_logits, loss

    def count_parameters(self) -> Dict[str, Any]:
        """Count exact unique parameters directly from model tensors."""
        seen_ptrs = set()
        total = 0
        trainable = 0
        groups: Dict[str, int] = {
            "tok_embeddings": 0,
            "lm_head_untied": 0,
            "attention": 0,
            "mlp_swiglu": 0,
            "rmsnorm": 0,
            "other": 0,
        }
        for name, param in self.named_parameters():
            ptr = param.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            n = param.numel()
            total += n
            if param.requires_grad:
                trainable += n
            if name.startswith("tok_embeddings"):
                groups["tok_embeddings"] += n
            elif name.startswith("lm_head"):
                groups["lm_head_untied"] += n
            elif ".self_attn." in name:
                groups["attention"] += n
            elif ".mlp." in name:
                groups["mlp_swiglu"] += n
            elif "norm" in name:
                groups["rmsnorm"] += n
            else:
                groups["other"] += n

        groups["non_embedding"] = total - groups["tok_embeddings"] - groups["lm_head_untied"]
        groups["total"] = total
        return {
            "total": total,
            "trainable": trainable,
            "unique_tensors": len(seen_ptrs),
            "breakdown": groups,
        }

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        device_type: str = "cuda",
        use_fused: bool = True,
    ) -> Tuple[torch.optim.AdamW, bool]:
        """Create AdamW with weight decay on 2D+ weight matrices only.

        Biases and RMSNorm parameters (1D tensors) receive weight_decay=0.0.
        Tied weights are deduplicated by Parameter identity / data_ptr.
        """
        decay_params: List[nn.Parameter] = []
        nodecay_params: List[nn.Parameter] = []
        seen_ptrs = set()

        for _, param in self.named_parameters():
            if not param.requires_grad:
                continue
            ptr = param.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]

        import inspect

        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        fused_enabled = bool(use_fused and fused_available and device_type == "cuda")
        extra_kwargs = {"fused": True} if fused_enabled else {}
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=learning_rate,
            betas=betas,
            eps=eps,
            **extra_kwargs,
        )
        return optimizer, fused_enabled

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id: Optional[int] = 50_256,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressively generate tokens with temperature, top-k, and top-p."""
        was_training = self.training
        self.eval()
        try:
            tokens = input_ids.clone()
            if max_new_tokens <= 0:
                return tokens

            # Keep prompt within context window.
            if tokens.size(1) > self.config.max_seq_len:
                tokens = tokens[:, -self.config.max_seq_len :]

            bsz = tokens.size(0)
            finished = torch.zeros(bsz, dtype=torch.bool, device=tokens.device)
            past_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None

            for step in range(max_new_tokens):
                if tokens.size(1) >= self.config.max_seq_len:
                    # Slide window cleanly and disable stale cache when context is full.
                    idx_cond = tokens[:, -self.config.max_seq_len :]
                    logits, _ = self.forward(idx_cond, use_cache=False)
                    past_kv = None
                elif use_cache and past_kv is not None:
                    logits, _, past_kv = self.forward(
                        tokens[:, -1:], past_key_values=past_kv, use_cache=True
                    )
                elif use_cache:
                    logits, _, past_kv = self.forward(tokens, use_cache=True)
                else:
                    logits, _ = self.forward(tokens, use_cache=False)

                assert logits is not None
                next_logits = logits[:, -1, :].to(torch.float32)

                if temperature <= 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    next_logits = next_logits / temperature

                    if top_k is not None and top_k > 0:
                        k = min(top_k, next_logits.size(-1))
                        threshold = torch.topk(next_logits, k, dim=-1).values[..., -1, None]
                        next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))

                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
                        sorted_probs = F.softmax(sorted_logits, dim=-1)
                        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                        remove_mask = cumulative_probs > top_p
                        # Shift mask right so the token crossing top_p is kept (at least 1 token).
                        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                        remove_mask[..., 0] = False
                        indices_to_remove = remove_mask.scatter(1, sorted_indices, remove_mask)
                        next_logits = next_logits.masked_fill(indices_to_remove, float("-inf"))

                    probs = F.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                if eos_token_id is not None:
                    pad_id = eos_token_id
                    next_token = torch.where(
                        finished.unsqueeze(1),
                        torch.full_like(next_token, pad_id),
                        next_token,
                    )
                    finished = finished | (next_token.squeeze(1) == eos_token_id)

                tokens = torch.cat((tokens, next_token), dim=1)
                if eos_token_id is not None and bool(finished.all()):
                    break

            return tokens
        finally:
            if was_training:
                self.train()


def strip_compiled_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip torch.compile ('_orig_mod.') and DDP ('module.') key prefixes."""
    cleaned: Dict[str, Any] = {}
    for key, val in state_dict.items():
        new_key = key
        while True:
            if new_key.startswith("_orig_mod."):
                new_key = new_key[len("_orig_mod.") :]
            elif new_key.startswith("module."):
                new_key = new_key[len("module.") :]
            else:
                break
        cleaned[new_key] = val
    return cleaned


if __name__ == "__main__":
    import json

    print("=== Optimus Model Verification ===")
    cfg = OptimusConfig()
    print("Model Configuration:")
    print(json.dumps(cfg.to_dict(), indent=2))
    print(f"Attention type : {cfg.attention_type}")
    print(f"Head dimension : {cfg.head_dim}")

    # CUDA & BF16 capability check
    cuda_ok = torch.cuda.is_available()
    bf16_cuda_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    print(f"\nPyTorch version     : {torch.__version__}")
    print(f"CUDA available      : {cuda_ok}")
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        print(f"GPU device          : {props.name} ({props.total_memory / 1e9:.2f} GB, sm_{props.major}{props.minor})")
        print(f"CUDA BF16 supported : {bf16_cuda_ok}")
    else:
        print("Running verification on CPU (BF16 weights & forward/backward).")

    device = torch.device("cuda" if cuda_ok else "cpu")
    amp_dtype = torch.bfloat16

    # Check if full 200M model fits comfortably for a tiny local smoke test.
    torch.manual_seed(42)
    model = OptimusModel(cfg).to(device)
    model.assert_weights_tied()

    counts = model.count_parameters()
    expected = cfg.parameter_breakdown()
    print("\nExact Parameter Verification (actual vs analytical):")
    print(f"  Total parameters     : {counts['total']:,} (analytical: {expected['total']:,})")
    print(f"  Trainable parameters : {counts['trainable']:,}")
    print(f"  Unique param tensors : {counts['unique_tensors']}")
    for k, v in counts["breakdown"].items():
        if k != "other" or v != 0:
            print(f"    {k:18s}: {v:>12,} (analytical: {expected.get(k, 0):>12,})")

    assert counts["total"] == expected["total"], "Mismatch between actual and analytical parameter count!"
    assert counts["trainable"] == counts["total"], "All parameters should be trainable!"
    assert 195_000_000 <= counts["total"] <= 210_000_000, "Parameter count outside [195M, 210M]!"

    # Probe SDPA backend honestly.
    backends, backend_desc = detect_sdpa_backend(device, amp_dtype, cfg.head_dim, preference="auto")
    print(f"\nSDPA backend probe  : {backend_desc}")

    # Dummy BF16 forward, loss, backward, and gradient verification.
    # On CUDA, keep FP32 master weights + BF16 autocast (matching H100 training).
    # On CPU-only hosts with tight RAM, cast weights to BF16 and use a compact
    # batch/sequence shape to avoid exhausting host memory.
    seq_len = 16 if not cuda_ok else 128
    batch_size = 1 if not cuda_ok else 2
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

    if not cuda_ok:
        model = model.to(dtype=amp_dtype)
    model.train()
    model.zero_grad(set_to_none=True)

    with sdpa_backend_context(backends):
        if cuda_ok:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits, loss = model(x, targets=y)
        else:
            logits, loss = model(x, targets=y)

    assert logits is not None and loss is not None
    expected_random_loss = math.log(cfg.vocab_size)
    print(f"\nDummy BF16 forward  : logits={tuple(logits.shape)} dtype={logits.dtype}")
    print(f"Dummy CE loss       : {loss.item():.4f} (expected ~ln({cfg.vocab_size})={expected_random_loss:.4f})")
    assert torch.isfinite(loss), "Loss is not finite!"

    loss.backward()

    missing_grads = []
    nonfinite_grads = []
    zero_grads = []
    for name, p in model.named_parameters():
        if p.grad is None:
            missing_grads.append(name)
        elif not torch.isfinite(p.grad).all():
            nonfinite_grads.append(name)
        elif float(p.grad.abs().max().item()) == 0.0:
            zero_grads.append(name)

    assert not missing_grads, f"Missing gradients: {missing_grads}"
    assert not nonfinite_grads, f"Non-finite gradients: {nonfinite_grads}"
    assert not zero_grads, f"Zero gradients: {zero_grads}"
    assert model.lm_head.weight.grad.data_ptr() == model.tok_embeddings.weight.grad.data_ptr(), (
        "Tied weight gradients must share storage!"
    )
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    print(f"Backward & grad chk : PASS (all params have finite non-zero grads, raw norm={grad_norm.item():.4f})")

    # Verify KV-cache equivalence with full forward.
    model.eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 12), device=device)
    with torch.no_grad():
        logits_full, _ = model(prompt, use_cache=False)
        _, _, kv = model(prompt[:, :8], use_cache=True)
        logits_step, _, _ = model(prompt[:, 8:], past_key_values=kv, use_cache=True)
        max_diff = (logits_full[:, 8:, :] - logits_step).abs().max().item()
    kv_tol = 2e-2 if not cuda_ok else 1e-4
    print(f"KV-cache max diff   : {max_diff:.6e} (tol={kv_tol:.0e})")
    assert max_diff < kv_tol, f"KV-cache mismatch too large: {max_diff}"

    # Verify autoregressive generation smoke test.
    gen_out = model.generate(prompt[:, :6], max_new_tokens=5, temperature=0.8, top_k=20, top_p=0.9)
    print(f"Generation smoke    : input={tuple(prompt[:, :6].shape)} -> output={tuple(gen_out.shape)}")
    assert gen_out.shape == (1, 11)

    print("\nALL OPTIMUS MODEL VERIFICATION CHECKS PASSED.")
