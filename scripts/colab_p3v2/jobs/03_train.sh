#!/usr/bin/env bash
# R1 3단계: 세 모델 × 시드 3 학습(v1과 같은 규칙). G4 한 장이라 9개 모두 GPU 0에서 동시에 돈다.
set -uo pipefail
source /content/w/env.sh
export P3_COLLISION=fingers DATA=../data/p3v2 SM=../runs/p3v2_probe/self_matrix.json OUT=../runs/p3v2 P3_PY=$PY GPU_DDPM=0 GPU_MLP=0
bash scripts/p3_train_all.sh
echo JOB03_OK
