#!/usr/bin/env bash
# 01 재시도: 손가락 구 설정·check_env는 01에서 끝났다. v1 재생 경로 대조만 다시 돈다.
set -euo pipefail
source /content/w/env.sh
cp /content/w/jobs/check_fingers_v1.py sim/p3/check_fingers_v1.py
P3_COLLISION=fingers $PY sim/p3/check_fingers_v1.py --v1 results/p3 --data ../v1ref \
  --self-matrix ../runs/p3v2_probe/self_matrix.json --out results/p3v2/check_fingers_v1.json
cp ../runs/p3v2_probe/check_env.json results/p3v2/check_env.json
echo JOB01B_OK
