#!/usr/bin/env bash
set -euo pipefail

halo launch sft configs/qwen3.5-35b-a3b-sentinel.yaml -n 1

python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir /tmp/qwen3.5-35b-a3b-sentinel-lora \
  --output_dir /tmp/qwen3.5-35b-a3b-sentinel-merged \
  --streaming
