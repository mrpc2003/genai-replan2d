#!/usr/bin/env bash
# P3 세 모델 본 학습(E2와 같은 규칙: 시드 11·29·47, 40만 회, 2만 회마다 EMA 0.999 저장, AdamW 3e-4, wd 1e-4, 배치 256).
# 서버 project/ 에서 실행한다. ddpm은 GPU0, MLP 둘은 GPU1. 저장 때마다 E2 기준 구성으로 val을 평가해 val_log.jsonl에 남긴다.
set -u
cd "$(dirname "$0")/.."
# v2(R1, Colab 등)는 환경변수로 경로와 파이썬을 바꾼다. 기본값은 v1 서버 설정 그대로다.
DATA=${DATA:-../data/p3}
SM=${SM:-../runs/p3_probe/self_matrix.json}
OUT=${OUT:-../runs/p3}
PY=${P3_PY:-bash sim/isaac_python.sh}
GPU_DDPM=${GPU_DDPM:-0}
GPU_MLP=${GPU_MLP:-1}
mkdir -p "$OUT"
run() {
  local kind=$1 seed=$2 gpu=$3
  CUDA_VISIBLE_DEVICES=$gpu $PY sim/p3/train_p3.py --kind "$kind" --seed "$seed" --data $DATA \
    --self-matrix $SM --out "$OUT/${kind}_s$seed" --updates 400000 --ckpt-every 20000 --threads 2 \
    > "$OUT/train_${kind}_s$seed.log" 2>&1
  echo "$kind s$seed rc=$?"
}
for s in 11 29 47; do
  run ddpm $s "$GPU_DDPM" &
  run single $s "$GPU_MLP" &
  run twohead $s "$GPU_MLP" &
done
wait
for k in ddpm single twohead; do for s in 11 29 47; do echo "== $k s$s"; tail -n 1 "$OUT/${k}_s$s/val_log.jsonl" | cut -c1-200; done; done
