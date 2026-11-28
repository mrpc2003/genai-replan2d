#!/usr/bin/env bash
# 서버 → 맥 결과 회수. 인자: results 아래 폴더 이름(예: e2 e3).
set -euo pipefail
cd "$(dirname "$0")/.."
for d in "$@"; do
  mkdir -p "results/$d"
  rsync -a "milab_pro6000_dev:/workspace/mart_team2/genai-replan2d/project/results/$d/" "results/$d/"
done
