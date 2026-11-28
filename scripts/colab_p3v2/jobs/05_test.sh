#!/usr/bin/env bash
# R1 5단계: 동결 계획의 sha256을 확인하고 test·OOD test를 한 번 연다. 이어서 결과표·분석.
set -euo pipefail
source /content/w/env.sh
export P3_COLLISION=fingers
A="--data ../data/p3v2 --runs ../runs/p3v2 --self-matrix ../runs/p3v2_probe/self_matrix.json --out results/p3v2 --device cuda:0"
echo "GPU 사용 프로세스(비어 있어야 함):"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
$PY sim/p3/p3_exp.py --stage test $A --plan-sha "$(cat results/p3v2/frozen_plan.sha256)"
$PY sim/p3/p3_exp.py --stage report $A > /dev/null
$PY scripts/p3_analysis.py results/p3v2 > /dev/null
ls -la results/p3v2
echo JOB05_OK
