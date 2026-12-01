#!/usr/bin/env bash
# 중간 발표의 2개 모델 × 3개 rank를 같은 학습 설정으로 실행한다.
set -euo pipefail

cd "$(dirname "$0")"
output_root=${1:-runs/seed42}
for model in kakaocorp/kanana-2-3b-instruct Qwen/Qwen3.5-2B; do
  for rank in 8 16 32; do
    python3 scripts/train_lora.py --model "$model" --rank "$rank" \
      --out "$output_root/${model##*/}-r$rank"
  done
done
