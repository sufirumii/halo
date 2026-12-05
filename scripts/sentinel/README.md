# Halo-Competition-Qwen3.5-35B-A3B-Sentinel

Post-training [`Qwen/Qwen3.5-35B-A3B`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) with Halo SFT for multi-turn tool-error recovery (**White Circle Halo Competition**, `ft-hf` post-training track).

<p align="center">
  <img width="1800" height="962" alt="Qwen3.5-35B-A3B-Sentinel Overview" src="https://github.com/user-attachments/assets/73f27263-27ac-4940-be6e-e7f58952e015" />
</p>

<p align="center">
  <img width="2641" height="1039" alt="Qwen3.5-35B-A3B-Sentinel Benchmark Summary" src="https://github.com/user-attachments/assets/d26546a5-b669-4cea-be76-ac1674032147" />
</p>

---

## Table of Contents

- [Overview](#overview)
- [Benchmark Results](#benchmark-results-3-seed-held-out-evaluation)
- [Method & Data Curation](#method--data-curation)
- [Repository Structure](#repository-structure)
- [Reproduce](#reproduce)
- [Limitations](#limitations)
- [License & Credits](#license--credits)

---

## Overview

**Qwen3.5-35B-A3B-Sentinel** ([`Rumiii/Qwen3.5-35B-A3B-Sentinel`](https://huggingface.co/Rumiii/Qwen3.5-35B-A3B-Sentinel)) is a post-trained Mixture-of-Experts (MoE) agentic model built with **Halo 1.3.0** to keep working when an external tool call fails. Instead of stalling or repeating the same failed call when a tool returns an empty result or an error, Sentinel reformulates query parameters and recovers, while preserving general multi-turn function calling.

### Key Artifacts

| Artifact | Link / Value |
|---|---|
| **Competition Track** | White Circle Halo Competition — `ft-hf` |
| **Base Model** | [`Qwen/Qwen3.5-35B-A3B`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) (35B total / 3B active, hybrid Gated DeltaNet + Attention MoE) |
| **Fine-Tuned Model (Merged BF16)** | [`Rumiii/Qwen3.5-35B-A3B-Sentinel`](https://huggingface.co/Rumiii/Qwen3.5-35B-A3B-Sentinel) |
| **Curated Dataset (80/20 Split)** | [`Rumiii/agentic-tool-recovery-mix`](https://huggingface.co/datasets/Rumiii/agentic-tool-recovery-mix) (`6,614` train / `1,654` test) |
| **Training Framework** | Halo 1.3.0 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) |
| **Compute Platform** | Hugging Face Jobs — 1× NVIDIA RTX PRO 6000 Blackwell (96 GB) |
| **Team Lead** | `@Rumiii` |

---

## Benchmark Results (3-Seed Held-Out Evaluation)

### Evaluation Setup

- **Data:** held-out 20% test split of [`Rumiii/agentic-tool-recovery-mix`](https://huggingface.co/datasets/Rumiii/agentic-tool-recovery-mix) (`test` split, zero overlap with training)
- **Seeds:** `42, 43, 44`
- **Cases:** 200 stratified per seed (100 `agentic-tool-recovery` + 100 `apigen-mt-5k`), 600 total evaluations per model
- **Inference settings:** BF16, non-thinking mode (`enable_thinking=False`), `temperature=0.2`, `top_p=0.95`, `max_new_tokens=256`

### Results by Split (3-Seed Mean)

| Split | Metric | Base (`Qwen/Qwen3.5-35B-A3B`) | `Qwen3.5-35B-A3B-Sentinel` | Delta |
|---|---|---|---|---|
| **Overall Held-Out Test** | Exact Match (Name + Args) | 33.17% | **46.83%** | **+13.66 pts** |
| **Overall Held-Out Test** | Tool Name Accuracy | 89.33% | **95.50%** | **+6.17 pts** |
| **Tool-Error Recovery** | Exact Match (Name + Args) | 13.67% | **38.00%** | **+24.33 pts (2.78×)** |
| **Tool-Error Recovery** | Tool Name Accuracy | 92.00% | **100.00%** | **+8.00 pts** |
| **General Tool Use (`APIGen-MT`)** | Exact Match (Name + Args) | 52.67% | **55.67%** | **+3.00 pts** |
| **General Tool Use (`APIGen-MT`)** | Tool Name Accuracy | 86.67% | **91.00%** | **+4.33 pts** |

### Per-Seed Overall Exact Match

| Seed | Base | Sentinel |
|---|---|---|
| `42` | `0.340` | **`0.465`** |
| `43` | `0.310` | **`0.485`** |
| `44` | `0.345` | **`0.455`** |

### Summary

Tool-error recovery exact match improves **2.78×** (`13.67% → 38.00%`) with **100.00%** tool-name accuracy, while general multi-turn function calling on `APIGen-MT` shows zero regression (`52.67% → 55.67%`).

---

## Method & Data Curation

### 1. Source Mixing & Normalization

Implemented in `scripts/sentinel/prepare_dataset.py`.

- [`CompassioninMachineLearning/agentic-tool-recovery-sft`](https://huggingface.co/datasets/CompassioninMachineLearning/agentic-tool-recovery-sft) (3,750 trajectories): teaches recovery from empty or failed tool results (`broad_to_city`, `two_wrong_then_city`, `keyword_refine`, `bad_keyword_recover`) alongside `direct_success`.
- [`Salesforce/APIGen-MT-5k`](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) (5,000 dialogues): converted from ShareGPT into OpenAI `messages` + `tools` format to preserve general multi-turn tool use.
- Deduplicated by SHA-256 of the system + first user message (`8,268` unique trajectories).
- Split 80/20, stratified by `pattern` (`seed=42`): `6,614` train / `1,654` test.

### 2. Halo SFT & BF16 Merge

Configured in `configs/qwen3.5-35b-a3b-sentinel.yaml`.

- **Adapter:** 4-bit QLoRA (`r=64`, `alpha=128`, `dropout=0.05`) on `q_proj`, `k_proj`, `v_proj`, `o_proj`, with `use_grouped_gemm: false` and `attn_implementation: flash_attention_2`.
- **Training:** 1 epoch (225 packed steps at `max_length=8192`, effective batch size 16, cosine LR `1e-4`, 32 warmup steps).
- **Template & masking:** `jinja-templates/qwen3/qwen3.5-native.jinja`, with loss masked to assistant completions only.
- **Merge:** folded back into standalone BF16 weights via `scripts/after_training/merge_peft_adapters.py --streaming`.

---

## Repository Structure

```text
├── artifacts/
│   └── eval_results.json                   # Raw 3-seed benchmark results
├── competition/
│   ├── SUBMISSION.md                       # 1-page Halo submission summary
│   └── submission.yaml                     # Halo competition manifest (schema: 1)
├── configs/
│   └── qwen3.5-35b-a3b-sentinel.yaml       # Halo SFT LoRA recipe
├── scripts/sentinel/
│   ├── prepare_dataset.py                  # Dataset mixing, deduplication & 80/20 split
│   ├── eval_sentinel.py                    # 3-seed Base vs. Sentinel evaluator
│   └── run_train_and_merge.sh              # End-to-end Halo train + merge script
└── tests/cpu/sentinel/
    ├── test_prepare_dataset.py             # CPU unit tests for normalization & dedup
    └── test_eval_parser.py                 # CPU unit tests for Qwen3.5 tool-call parsing
```

---

## Reproduce

Run inside Halo's Blackwell container (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).

### 1. Build and push the 80/20 mixed dataset

```bash
python scripts/sentinel/prepare_dataset.py --target_repo Rumiii/agentic-tool-recovery-mix --public
```

### 2. Train with Halo SFT and merge adapter to BF16

```bash
bash scripts/sentinel/run_train_and_merge.sh
```

### 3. Run the 3-seed Base vs. Sentinel evaluation

Takes ~45 min on 1× RTX PRO 6000.

```bash
python scripts/sentinel/eval_sentinel.py \
  --base_model Qwen/Qwen3.5-35B-A3B \
  --tuned_model Rumiii/Qwen3.5-35B-A3B-Sentinel \
  --eval_dataset Rumiii/agentic-tool-recovery-mix \
  --seeds 42 43 44 \
  --out_json /tmp/eval_results.json
```

### 4. Run CPU unit tests

```bash
pytest -v tests/cpu/sentinel
```

---

## Limitations

- **Single-step offline evaluation:** scores the next tool call on held-out trajectories rather than end-to-end live environment completion.
- **Synthetic recovery domain:** `agentic-tool-recovery-sft` uses synthetic travel-booking tools; validate on your own schemas before production deployment.
- **Non-thinking mode & scope:** evaluated in non-thinking mode (`enable_thinking=False`) without general-capability regression suites (coding, math, vision).

---

## License & Credits

- **Project Code** (`scripts/sentinel/`, `configs/`, `tests/cpu/sentinel/`): Apache-2.0
- **Halo Framework:** Halo License by White Circle
- **Base Model:** [`Qwen/Qwen3.5-35B-A3B`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) (Qwen Team)
- **Source Datasets:** [`CompassioninMachineLearning/agentic-tool-recovery-sft`](https://huggingface.co/datasets/CompassioninMachineLearning/agentic-tool-recovery-sft) (CC-BY-4.0) and [`Salesforce/APIGen-MT-5k`](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) (CC-BY-NC-4.0)
