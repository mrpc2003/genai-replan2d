#!/usr/bin/env bash
# 맥 → 서버 코드 동기화. results/는 서버에서 만들어지므로 보내지도 지우지도 않는다(서버 → 맥으로만 회수).
set -euo pipefail
cd "$(dirname "$0")/.."
rsync -a --delete --exclude data --exclude runs --exclude codex_logs --exclude .venv --exclude results \
    ./ milab_pro6000_dev:/workspace/mart_team2/genai-replan2d/project/
ssh milab_pro6000_dev 'git -C /workspace/mart_team2/genai-replan2d/project log --oneline -n 1'
