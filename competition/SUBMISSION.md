# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-35B-A3B
- Best-use tracks: none
- Team lead: @sufirumii
- Branch of the public fork that holds the final code: work

## What changed and why

`Qwen/Qwen3.5-35B-A3B` was post-trained with Halo SFT on a deduplicated, stratified 80/20 mix of `CompassioninMachineLearning/agentic-tool-recovery-sft` (3,750 trajectories) and `Salesforce/APIGen-MT-5k` (5,000 trajectories), yielding 6,614 training and 1,654 held-out test trajectories. Training used 4-bit QLoRA (`r=64`, `alpha=128` on attention projections `q_proj`, `k_proj`, `v_proj`, `o_proj`) with `qwen3.5-native.jinja` for 1 epoch (225 packed steps at `max_length=8192`) and was merged into standalone BF16 weights (`Rumiii/Qwen3.5-35B-A3B-Sentinel`). Mixing general multi-turn tool-use data with tool-error recovery trajectories improved recovery exact-match accuracy 2.78x while preserving general function calling.

## Result

Measured across 3 seeds (`42, 43, 44`; 200 stratified held-out test samples per seed: 100 `agentic-tool-recovery` + 100 `apigen-mt-5k`) on `1x NVIDIA RTX PRO 6000 Blackwell (96 GB)` in BF16 with `enable_thinking=False`:

- Overall Held-Out Test (Exact Match): `0.3317` (base) -> `0.4683` (Sentinel, `+0.1366`)
- Overall Held-Out Test (Tool Name Acc): `0.8933` (base) -> `0.955` (Sentinel)
- Tool-Error Recovery (Exact Match): `0.1367` (base) -> `0.38` (Sentinel, `+0.2433`)
- Tool-Error Recovery (Tool Name Acc): `0.92` (base) -> `1.0` (Sentinel)
- APIGen-MT General Tool Use (Exact Match): `0.5267` (base) -> `0.5567` (Sentinel, `+0.03`)
- APIGen-MT General Tool Use (Tool Name Acc): `0.8667` (base) -> `0.91` (Sentinel)

## How to reproduce

```bash
python scripts/sentinel/eval_sentinel.py --base_model Qwen/Qwen3.5-35B-A3B --tuned_model Rumiii/Qwen3.5-35B-A3B-Sentinel --eval_dataset Rumiii/agentic-tool-recovery-mix --seeds 42 43 44 --out_json /tmp/eval_results.json
```

Requires 1x `RTX 6000 PRO` (96 GB); takes ~45 minutes for all 3 seeds across both models.

## What it builds on

- https://huggingface.co/Qwen/Qwen3.5-35B-A3B
- https://huggingface.co/datasets/CompassioninMachineLearning/agentic-tool-recovery-sft
- https://huggingface.co/datasets/Salesforce/APIGen-MT-5k

## Limits

Evaluated on the 20% held-out stratified test split (`Rumiii/agentic-tool-recovery-mix`) in non-thinking mode (`enable_thinking=False`); live-environment TAC execution and general non-tool-use regression suites were not run.

## Acknowledgment

- Rules read and accepted by: @sufirumii, 2026-12-06
