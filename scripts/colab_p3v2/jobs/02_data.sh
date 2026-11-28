#!/usr/bin/env bash
# R1 2단계: v2 충돌 모델로 데이터 재생성. v1과 같은 분할 시드·작업자 수(24)·장면 수(train 40,000 / val 500 / test 500 / OOD 500).
set -euo pipefail
source /content/w/env.sh
export P3_COLLISION=fingers
$PY sim/p3/make_data.py --out ../data/p3v2 --self-matrix ../runs/p3v2_probe/self_matrix.json \
  --n-train 40000 --n-val 500 --n-test 500 --n-ood-test 500 --workers 24
cp ../data/p3v2/manifest.json results/p3v2/data_manifest.json
sha256sum ../data/p3v2/*.npz | tee results/p3v2/data_sha256.txt
echo JOB02_OK
