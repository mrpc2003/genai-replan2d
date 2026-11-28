#!/usr/bin/env bash
# E3(val 예산 비교·구성 동결) 실행기. E2 학습과 체크포인트 선택이 끝나 GPU가 빈 뒤에 실행한다.
# 테스트 분할은 읽지 않는다. 동결 계획은 맥 저장소에 커밋한 뒤 E4를 따로 시작한다.
set -euo pipefail
W=/workspace/mart_team2/genai-replan2d
cd "$W/project"
export MPLBACKEND=Agg MPLCONFIGDIR=$W/home/.cache/mpl HOME=$W/home
PY=../.venv/bin/python
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$busy" -ne 0 ]; then echo "GPU에 다른 작업 ${busy}개: 측정 중단"; nvidia-smi; exit 3; fi
$PY scripts/e3_val.py --stage estimate val freeze report --data ../data --runs ../runs/e2 \
    --sel results/e2/selection.json --out results/e3 --device cuda:0 --threads 4
sha256sum results/e3/frozen_plan.json | tee results/e3/frozen_plan.sha256
