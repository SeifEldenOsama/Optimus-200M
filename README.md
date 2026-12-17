# Optimus — 200M-Parameter Llama-Style LLM Pretraining from Scratch

Production-quality repository for **genuine pretraining from randomly initialized weights** of **Optimus**, a **200,910,848-parameter (~200.9M)** Llama-style decoder-only language model trained on **4,000,000,000 training tokens** (+ **50,000,000 validation tokens**) from `HuggingFaceFW/fineweb-edu` (`sample-10BT`) on an **NVIDIA H100 SXM5 80GB** GPU via **Modal**.

---

## 1. Project Overview

- **Model Name:** `Optimus`
- **Pretrained Base Weights (Hugging Face):** [`SeifElden2342532/optimus-200m`](https://huggingface.co/SeifElden2342532/optimus-200m)
- **Instruct SFT Weights (Hugging Face):** [`SeifElden2342532/optimus-200m-instruct`](https://huggingface.co/SeifElden2342532/optimus-200m-instruct)
- **Training Paradigm:** Pretraining from scratch (random Gaussian initialization; zero pretrained weights, zero LoRA/fine-tuning)
- **Dataset:** `HuggingFaceFW/fineweb-edu`, configuration `sample-10BT`
- **Token Budget:** `4,000,000,000` training tokens + `50,000,000` validation tokens (`4,050,000,000` total)
- **Planned Optimizer Budget:** `7,630` steps × `524,288` tokens/step = `4,000,317,440` tokens processed (~1.00008× over the 4B training corpus; ~20 tokens/param Chinchilla-optimal)
- **Target Hardware:** Single `NVIDIA H100 SXM5 80GB` on Modal (`gpu="H100!"`)
- **Project Budget Limit:** `$200.00` (pre-flight estimate: `~$28–$37`; actual 4B-token H100 training cost: **`$20.70`** in `4.20 hours`)

### Achieved Full Pretraining & Evaluation Results (`NVIDIA H100 80GB HBM3`)

| Metric | Observed Value |
|---|---|
| Status | `completed` (`full_pretraining_complete: true`) |
| Optimizer Steps / Tokens Processed | `7,630 / 7,630` (`4,000,317,440` tokens) |
| Final Train Loss | `3.0060` (`lr = 6.00e-05`, `gnorm = 0.187`) |
| Training-Loop Val Loss / PPL (`4,194,304` val tokens) | `3.0516` / `21.15` |
| **Full Validation Loss / Perplexity (`49,971,200` val tokens)** | **`3.0255`** / **`20.61`** (`eval_report.json`, `212.03 s`) |
| Steady Throughput | `279,380 tok/s` |
| Steady MFU (`palm` convention vs `989.4 TF` dense) | `42.57%` |
| SDPA Backend | `FLASH_ATTENTION` (verified on H100 `sm_90`, `bf16`, `hd=64`) |
| Runtime Optimizations | `torch.compile=True`, `adamw_fused=True` |
| Peak GPU VRAM | `48.98 GiB` |
| Elapsed GPU Training Time | `15,136.59 s` (`4.20 hours`) |
| Actual Training Cost (GPU + CPU + RAM) | **`$20.70`** |
| HF `LlamaForCausalLM` Export (`bfloat16`) | Verified reload (`logit_mean_abs_diff = 0.0077`, `max = 0.0847`) |

### Repository Layout

```text
llama-200m/
├── config.py          # Model/data/train configs, exact param counter, FLOPs & Modal cost calculators
├── model.py           # Optimus Transformer (RMSNorm, RoPE, SDPA causal MHA/GQA, SwiGLU, tied head)
├── prepare_data.py    # Streaming FineWeb-Edu pipeline, uint16 atomic shards, ShardedTokenDataset (memmap)
├── train.py           # BF16 + torch.compile + fused AdamW loop, 20-min atomic ckpts, dry-run, cost guard
├── modal_app.py       # Modal Volumes (/data, /checkpoints, /outputs), CPU prep, H100 train/eval/sft + CLI
├── eval.py            # Checkpoint eval, PPL, 10-prompt generation, verified HF LlamaForCausalLM export
├── sft.py             # Optional full-parameter Instruct SFT (SmolTalk/Alpaca, prompt masking, chat_template)
├── requirements.txt   # Pinned Python dependencies
├── .gitignore
├── README.md
├── tests/             # Local verification test suite
├── checkpoints/       # Local checkpoints (Modal uses Volume: optimus-checkpoints -> /checkpoints)
├── data/              # Local shards (Modal uses Volume: optimus-data -> /data)
└── outputs/           # Local logs/samples/HF exports (Modal uses Volume: optimus-outputs -> /outputs)
```

---

## 2. Architecture

Optimus implements a modern Llama-style pre-norm decoder-only Transformer in pure PyTorch ([`model.py`](model.py)):

- **Token Embeddings & Tied Output Head:** `nn.Embedding(50257, 1024)` tied directly to `lm_head.weight` (zero separate output matrix).
- **Pre-Norm RMSNorm:** Variance computed in `float32` (`rsqrt(mean(x^2) + 1e-5)`) before scaling, matching Hugging Face `LlamaRMSNorm`.
- **Rotary Positional Embeddings (RoPE):** Split-half (`rotate_half`) convention in `float32` (`theta = 10,000.0`), matching Hugging Face `LlamaRotaryEmbedding` 1-to-1 with zero Q/K weight permutation during export.
- **Causal Self-Attention (`F.scaled_dot_product_attention`):** Multi-Head Attention (`16` query heads, `16` KV heads, `head_dim=64`; codebase also supports GQA via `n_kv_heads`). Uses `is_causal=True, attn_mask=None` during training/prefill so Hopper FlashAttention / cuDNN attention kernels can engage when supported.
  - *Honest backend note:* PyTorch SDPA selects between `FLASH_ATTENTION`, `CUDNN_ATTENTION`, `EFFICIENT_ATTENTION`, and `MATH` based on hardware/dtype/shape. `detect_sdpa_backend()` actively probes kernel execution at startup rather than assuming FlashAttention-2.
- **SwiGLU Feed-Forward Network:** `down_proj(silu(gate_proj(x)) * up_proj(x))` with no linear biases.
- **Initialization:** Normal `N(0, 0.02)` with residual output projections (`o_proj`, `down_proj`) scaled by `0.02 / sqrt(2 * n_layers)`.

---

## 3. Model Configuration & Exact Parameter Count

### Architecture Design Rationale
Starting from the initial candidate (`n_layers=12, d_model=768, n_heads=12, head_dim=64`), reaching ~200M parameters purely by enlarging `intermediate_size` requires `d_ff=4864` (`201,408,000` params, `d_ff / d_model = 6.33x`), which yields an unusually wide MLP and larger activation memory. Adjusting to **`d_model=1024, n_heads=16, n_kv_heads=16, head_dim=64, n_layers=12, intermediate_size=2688`** hits **200,910,848** parameters with a textbook Llama SwiGLU ratio (`d_ff / d_model = 2.625x ≈ 8/3`) and 128-aligned Tensor Core dimensions (`2688 = 21 × 128`). Both configs are included in [`config.py`](config.py) (`--preset default` vs `--preset wide768`).

### Default `Optimus` Specification

| Parameter | Value |
|---|---|
| `vocab_size` | `50,257` (GPT-2 BPE) |
| `max_seq_len` | `2,048` |
| `n_layers` | `12` |
| `d_model` | `1,024` |
| `n_heads` / `n_kv_heads` | `16` / `16` (MHA) |
| `head_dim` | `64` |
| `intermediate_size` | `2,688` (SwiGLU) |
| `norm_eps` | `1e-5` |
| `rope_theta` | `10,000.0` |
| `tie_word_embeddings` | `True` |
| `attention_bias` / `mlp_bias` | `False` / `False` |
| Training precision | `BF16` mixed precision |

### Exact Parameter Breakdown

| Component | Formula | Exact Parameters | Share |
|---|---|---:|---:|
| Token Embeddings (tied with `lm_head`) | `50,257 × 1,024` | `51,463,168` | `25.61%` |
| Attention (`q,k,v,o` × 12 layers) | `12 × 4 × 1,024²` | `50,331,648` | `25.05%` |
| SwiGLU MLP (`gate,up,down` × 12 layers) | `12 × 3 × 1,024 × 2,688` | `99,090,432` | `49.32%` |
| RMSNorm (`2×12 + 1`) | `25 × 1,024` | `25,600` | `0.01%` |
| **Non-Embedding Parameters** | | `149,447,680` | `74.39%` |
| **Total Trainable Parameters** | | **`200,910,848`** | **`100.00%`** |

Target range check: `195,000,000 ≤ 200,910,848 ≤ 210,000,000`.

---

## 4. Dataset Source

- **Hugging Face Dataset:** `HuggingFaceFW/fineweb-edu`
- **Configuration / Split:** `sample-10BT` / `train`
- **Tokenizer:** GPT-2 BPE (`tiktoken` `"gpt2"` during fast batch encoding; `vocab_size=50,257`, `EOS=<|endoftext|>=50,256`)
- **Storage Dtype:** `uint16` (`2` bytes/token; ~`7.54 GiB` total for `4.05B` tokens)

---

## 5. Dataset Preparation

[`prepare_data.py`](prepare_data.py) implements streaming, cleaning, splitting, sharding, and memory-mapped loading:

1. **Streaming:** Uses `datasets.load_dataset(..., streaming=True)` so only streamed parquet batches are fetched.
2. **Cleaning & Safe Encoding:** Rejects non-string/empty/control-corrupted docs; normalizes `\r\n`; calls `encode_ordinary_batch` (prevents raw web text containing literal `<|endoftext|>` strings from injecting bogus EOS tokens or raising `tiktoken` errors), then appends `50,256` after each document.
3. **Leak-Free Document Split:** Hashes `document_key` with `blake2b` (`bucket % 10000 < 150` -> `val`, else `train`). Once either split reaches its exact target (`4,000,000,000` train or `50,000,000` val), surplus documents for that split are skipped rather than reassigned.
4. **Atomic Shards & Resumption:** Writes sequential `shard_00000.bin` files (`100M` tokens/train shard, `25M` tokens/val shard) via `.tmp` -> `fsync` -> `os.replace`, computes SHA-256 checksums, records `progress.json` at every committed shard boundary, and commits to Modal Volume `/data`. Resuming uses `dataset.skip(docs_seen)`.
5. **Zero Full-RAM Loading:** `ShardedTokenDataset` maps shards via read-only `np.memmap` and reads random `2,048`-token windows across shard boundaries via binary search (`np.searchsorted`).

---

## 6. Modal Setup

1. Install dependencies locally (including `modal`):

**Windows PowerShell:**
```powershell
cd llama-200m
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
cd llama-200m
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Authenticate Modal CLI (works identically in PowerShell and Linux):
```bash
modal setup
```

3. Modal resources created automatically on first run:
- App: `optimus-200m`
- Persistent Volumes:
  - `optimus-data` mounted at `/data`
  - `optimus-checkpoints` mounted at `/checkpoints`
  - `optimus-outputs` mounted at `/outputs`
- Region pinning is intentionally disabled (`region=None`) to avoid regional pricing multipliers (`1.15x–1.75x`).

---

## 7. Required Secrets & Credentials

- **Modal Account Token:** Configured via `modal setup` or `modal token new` (stored by Modal CLI in `~/.modal.toml`, never hardcoded in code).
- **Hugging Face Token (`HF_TOKEN`):** **Not required** for `HuggingFaceFW/fineweb-edu` (`sample-10BT`) or `gpt2` tokenizer, as both are public. (If you mirror private datasets or push exported models to a private Hub repo later, create a Modal secret via `modal secret create huggingface-secret HF_TOKEN=...`.)

---

## 8. Dry-Run Instructions

Always validate locally first, then run a controlled 100-step H100 dry run to measure real throughput, VRAM, and projected full-run cost before committing GPU hours.

### Step 8A: Local Unit & Smoke Tests

**Windows PowerShell:**
```powershell
python config.py
python model.py
pytest -v tests/test_optimus.py
```

**Linux:**
```bash
python3 config.py
python3 model.py
pytest -v tests/test_optimus.py
```

### Step 8B: Modal Cost Pre-Check (Free / Local)
```bash
modal run modal_app.py::cost_estimate
```

### Step 8C: Modal H100 Controlled Dry Run (100 Steps)
Prepares a `10M` train / `1M` val subset in `/data/dry_run`, runs `100` optimizer steps on H100 (`~$0.50` total), verifies checkpoint save/load/resume at step 50, writes segregated artifacts under `/checkpoints/dry_run` and `/outputs/dry_run_benchmark.json`, and prints a **measured-throughput projection** for the full 4B-token run:

```bash
modal run modal_app.py::dry_run
```

---

## 9. Full Pretraining Instructions

1. **Prepare the full 4.05B-token dataset on CPU (Function A):**
```bash
modal run modal_app.py::prepare_data
```
To verify shard byte sizes, SHA-256 checksums, and token ID ranges after preparation:
```bash
modal run modal_app.py::prepare_data --verify-only
```

2. **Optional: Re-project full cost using your measured dry-run `tok/s`:**
```bash
modal run modal_app.py::cost_estimate --measured-tps <DRY_RUN_TOKENS_PER_SEC>
```

3. **Launch full 4B-token pretraining on NVIDIA H100 SXM5 80GB (Function B):**
```bash
modal run modal_app.py::train
```
- Default hyperparameters: `micro_batch_size=32`, `grad_accum_steps=8` (`524,288` global batch tokens), `max_steps=7,630` (`4,000,317,440` tokens), `peak_lr=6e-4` (5% warmup = `382` steps, cosine decay to `6e-5`), `weight_decay=0.1` (2D+ weights only), `grad_clip=1.0`, BF16, `torch.compile`, fused AdamW, checkpoints every `20` minutes.
- To run detached in the background so closing your laptop does not interrupt the client:
```bash
modal run --detach modal_app.py::train
```

---

## 10. Resume Instructions

Training automatically checkpoints every **20 minutes**, on validation improvements (`best.pt`), on `SIGTERM`/`SIGINT`, and **10 minutes before Modal's 86,400s timeout**, committing `/checkpoints` after atomic `.tmp -> os.replace`.

To resume from the latest committed checkpoint on Modal:
```bash
modal run --detach modal_app.py::resume
```

To resume from a specific checkpoint file:
```bash
modal run --detach modal_app.py::resume --resume-path /checkpoints/ckpt_step_0003000.pt
```

Local CLI resume (if training locally on a single GPU):
```bash
python train.py --data-dir data --checkpoint-dir checkpoints --resume
```

---

## 11. Evaluation Instructions

Evaluate validation perplexity over the full 50M validation split, generate 10 prompt continuations (`outputs/samples.txt`), and export Hugging Face artifacts:

```bash
modal run modal_app.py::evaluate --checkpoint-path /checkpoints/ckpt_step_0007630.pt
```

*(Omitting `--checkpoint-path` defaults to `/checkpoints/best.pt`; passing `/checkpoints/ckpt_step_0007630.pt` ensures `eval_report.json` records `"full_pretraining_complete": true`.)*

To customize sampling parameters:
```bash
modal run modal_app.py::evaluate --checkpoint-path /checkpoints/ckpt_step_0007630.pt --temperature 0.7 --top-k 40 --top-p 0.9
```

Download generated samples, logs, and exported HF model directory from Modal Volumes to your local `outputs/` directory *(note: pass the existing `outputs` folder as the destination for `hf_optimus_200m` so Modal downloads it recursively as `outputs/hf_optimus_200m/`)*:

**Windows PowerShell:**
```powershell
modal volume get optimus-outputs hf_optimus_200m .\outputs
modal volume get optimus-outputs eval_report.json .\outputs\eval_report.json
modal volume get optimus-outputs samples.txt .\outputs\samples.txt
modal volume get optimus-outputs train_summary.json .\outputs\train_summary.json
modal volume get optimus-outputs metrics.jsonl .\outputs\metrics.jsonl
```

**Linux:**
```bash
modal volume get optimus-outputs hf_optimus_200m ./outputs
modal volume get optimus-outputs eval_report.json ./outputs/eval_report.json
modal volume get optimus-outputs samples.txt ./outputs/samples.txt
modal volume get optimus-outputs train_summary.json ./outputs/train_summary.json
modal volume get optimus-outputs metrics.jsonl ./outputs/metrics.jsonl
```

---

## 12. Hugging Face Export & Publishing

[`eval.py`](eval.py) strips any `torch.compile` (`_orig_mod.`) or DDP (`module.`) prefixes, builds a `LlamaConfig` (`model_type="llama"`, `tie_word_embeddings=True`), maps all weights 1-to-1 into `LlamaForCausalLM`, saves `model.safetensors`, `config.json`, and GPT-2 tokenizer files, reloads from disk, and asserts numerical logit equivalence against `OptimusModel`.

Load the exported model directly with `transformers` (locally from `./outputs/hf_optimus_200m` or directly from [`SeifElden2342532/optimus-200m`](https://huggingface.co/SeifElden2342532/optimus-200m)):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "SeifElden2342532/optimus-200m"  # or "./outputs/hf_optimus_200m"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

inputs = tok("Explain how photosynthesis works:", return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=100, temperature=0.8, top_p=0.95, do_sample=True)
print(tok.decode(out[0], skip_special_tokens=True))
```

To publish or update the exported folder on Hugging Face Hub (`hf upload` automatically creates the repo if missing):

```bash
hf auth login
hf upload SeifElden2342532/optimus-200m ./outputs/hf_optimus_200m .
```

---

## 13. Cost Estimation & Budget Safeguards

### Official Modal Rates Used (`modal.com/pricing`)
- **NVIDIA H100 SXM5 80GB:** `$0.001192 / sec` (`$4.2912 / hr`)
- **CPU:** `$0.0000131 / physical core / sec` (`$0.04716 / core-hr`; 1 physical core = 2 vCPUs)
- **Memory:** `$0.00000222 / GiB / sec` (`$0.007992 / GiB-hr`)
- **Persistent Volumes:** `$0.09 / GiB / month` (first `1 TiB / month` free on Starter/Team plans)

### FLOPs & MFU Convention
- Dense BF16 Tensor Core peak on H100 SXM5: **`989.4 TFLOPS`** (`1,978.9 TFLOPS` only applies with 2:4 structured sparsity and is NOT used here).
- Default FLOPs/token (`palm` convention): $6 N_{\text{total}} + 12 L d_{\text{model}} S = 1.5075\text{ GFLOP/token}$ (`6.03 × 10¹⁸` total FLOPs for `4,000,317,440` tokens).

### Estimated End-to-End Cost Breakdown

| Stage | Resources | Projected Time | Estimated Cost (USD) |
|---|---|---:|---:|
| Function A: Data Prep | 8 CPU cores, 32 GiB RAM | ~1.0 hr | `$0.63` |
| Function B: Dry Run (100 steps) | 1× H100 SXM5 + 8 CPU + 32 GiB | ~4–6 min | `~$0.45` |
| Function B: Full Pretraining (40% MFU, 1.25× buffer) | 1× H100 SXM5 + 8 CPU + 32 GiB (`$4.9242/hr`) | `4.23 h` raw / `5.29 h` buffered | `$26.05` (`$22.70` GPU-only) |
| *Conservative Full Pretraining (30% MFU, 1.25× buffer)* | *Same* | *`5.64 h` raw / `7.05 h` buffered* | *`$34.74` (`$30.27` GPU-only)* |
| Function C: Eval & HF Export | 1× H100 SXM5 + 4 CPU + 16 GiB | ~15 min | `$1.23` |
| Persistent Storage (`~21.1 GiB` total) | 7.54 GiB data + ~12 GiB ckpts + ~1.6 GiB outputs | 1 month | `$0.00` (within 1 TiB free; `$1.90` list) |
| **Total Estimated Project Cost** | | | **`~$28 – $37`** (`<$200` budget) |
| **Actual Measured Full Training (Observed)** | `1× H100 SXM5 + 8 CPU + 32 GiB` (`42.57%` MFU) | **`4.20 h`** (`15,136.6 s`) | **`$20.70`** (training run) |

### Safeguards
- Pre-flight check aborts before launching H100 training if projected cost exceeds `--budget-limit-usd` (`$200.00`) unless `--confirm-over-budget` is explicitly provided.
- Runtime billing tracker integrates actual wall-clock container seconds (`elapsed_gpu_seconds * container_cost_per_sec`) and halts cleanly after saving a checkpoint if `cumulative_cost >= budget_limit_usd`.
- Token targets are **never** silently reduced when approaching budget limits.

---

## 14. Troubleshooting

- **CUDA OOM during training:** Reduce `--micro-batch-size` from `32` to `16` and increase `--grad-accum-steps` from `8` to `16` so `global_batch_tokens` remains `524,288`.
- **SDPA not selecting FlashAttention:** Check `[sdpa] Backend selection` in startup logs. Ensure `dtype="bfloat16"`, `head_dim=64`, and no explicit `attn_mask` is passed during training (`is_causal=True` is required).
- **Modal Volume `reload()` error about open files:** Never mount `/data` and `/checkpoints` on the same Volume. This repo separates `optimus-data`, `optimus-checkpoints`, and `optimus-outputs` specifically so `ckpt_vol.commit()` never clashes with open `np.memmap` descriptors on `/data`.
- **`torch.compile` slow first step:** Step 1 includes Inductor graph compilation (~30–90s on H100). Throughput and MFU metrics exclude the initial warmup steps. Pass `--no-compile` only for debugging.
- **Local Windows NumPy / PyTorch ABI warning (`_ARRAY_API not found`):** Ensure `numpy<2` is installed when using `torch<=2.4` locally (`pip install "numpy>=1.26.4,<2.0"`), or upgrade to `torch>=2.5.1` (the Modal Linux container pins `torch==2.6.0` + `numpy>=1.26.4,<2.2`).
- **FineWeb-Edu streaming timeout:** `prepare_data.py` automatically retries up to 10 times with exponential backoff and resumes from `docs_seen` without duplicating committed shards. Simply re-run `modal run modal_app.py::prepare_data` if an entire job fails.

---

## 15. Optional Instruct Tuning (Supervised Fine-Tuning / SFT)

[`sft.py`](sft.py) and `modal_app.py::sft` convert the pretrained base model into an **Instruct / Chat** model without modifying any pretraining checkpoints, datasets, or base exports (SFT outputs are isolated under `checkpoints/sft/`, `outputs/sft/`, and `outputs/hf_optimus_200m_instruct/`):

- **Prompt & Padding Masking:** Masks system/user turns and padding with `labels = -100`, computing loss only on assistant tokens and the `<|endoftext|>` stop token (`50,256`).
- **Chat Template:** Installs a matching Jinja2 `chat_template` on the tokenizer so `tokenizer.apply_chat_template(...)` works out of the box after export.
- **Supported Sources:** Defaults to `HuggingFaceTB/smoltalk` (`all`, 50,000 examples, 2 epochs, `lr = 3e-5`) explicitly mixed with `everyday-conversations` (`×3` upsampled train split for multi-turn greetings & casual chat, held out cleanly from validation). Also supports `yahma/alpaca-cleaned`, `--no-everyday`, `--everyday-repeat`, and custom `.jsonl` datasets.

### Achieved Instruct SFT Results (`HuggingFaceTB/smoltalk` `all` + `everyday-conversations` on H100)

| Metric | Observed Value |
|---|---|
| Base Checkpoint | `/outputs/hf_optimus_200m` (`SeifElden2342532/optimus-200m`) |
| Dataset Mixture | `50,000` train / `1,000` val (`all` + `2,147` unique `everyday-conversations` ×`3` -> `6,441` train, `113` val) |
| Schedule | `2` epochs (`1,562` / `1,564` steps, global batch `64`) |
| Tokens Seen / Supervised | `75,542,250` total / `54,970,087` assistant+EOS tokens |
| Baseline -> Final SFT Val Loss | `2.4498` -> **`1.8753`** |
| Final SFT Val Perplexity | **`6.52`** (`6.5226`) |
| Final Train Loss | `1.9500` |
| Elapsed Time / Cost | `1,132.5 s` (`18.87 min`) / **`$1.38`** |
| HF Export (`bfloat16`) | Verified reload + `chat_template` (`200,910,848` params) |

### Run Instruct SFT on Modal (H100)

```bash
# Default: fine-tunes on 50k SmolTalk (all + everyday-conversations x3, ~19 min)
modal run modal_app.py::sft

# Or explicitly start from the published Hugging Face repo or Alpaca dataset
modal run modal_app.py::sft --base-model SeifElden2342532/optimus-200m --dataset-name yahma/alpaca-cleaned
```

### Download & Upload the Instruct Model

**Windows PowerShell:**
```powershell
modal volume get --force optimus-outputs hf_optimus_200m_instruct .\outputs
modal volume get --force optimus-outputs sft/sft_report.json .\outputs\sft_report.json
modal volume get --force optimus-outputs sft/sft_samples.txt .\outputs\sft_samples.txt

hf upload SeifElden2342532/optimus-200m-instruct .\outputs\hf_optimus_200m_instruct .
```

**Linux:**
```bash
modal volume get --force optimus-outputs hf_optimus_200m_instruct ./outputs
modal volume get --force optimus-outputs sft/sft_report.json ./outputs/sft_report.json
modal volume get --force optimus-outputs sft/sft_samples.txt ./outputs/sft_samples.txt

hf upload SeifElden2342532/optimus-200m-instruct ./outputs/hf_optimus_200m_instruct .
```

### Inference with `apply_chat_template`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "SeifElden2342532/optimus-200m-instruct"  # or "./outputs/hf_optimus_200m_instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "What is the capital of Egypt?"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=128,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.12,
        do_sample=True,
    )
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
