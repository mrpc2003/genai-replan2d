#!/usr/bin/env bash
# E4(ID·OOD 최종 테스트) 실행기. 인자: 맥 저장소에 커밋된 frozen_plan.json의 sha256.
set -euo pipefail
SHA=${1:?frozen_plan.json sha256}
W=/workspace/mart_team2/genai-replan2d
cd "$W/project"
export MPLBACKEND=Agg MPLCONFIGDIR=$W/home/.cache/mpl HOME=$W/home
PY=../.venv/bin/python
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$busy" -ne 0 ]; then echo "GPU에 다른 작업 ${busy}개: 측정 중단"; nvidia-smi; exit 3; fi
$PY scripts/e4_test.py --stage test report --data ../data --runs ../runs/e2 --sel results/e2/selection.json \
    --plan results/e3/frozen_plan.json --plan-sha "$SHA" --out results/e4 --device cuda:0 --threads 4
$PY scripts/e4_figs.py --data ../data --runs ../runs/e2 --e2 results/e2 --e3 results/e3 --e4 results/e4 \
    --out results/e4 --device cuda:0
