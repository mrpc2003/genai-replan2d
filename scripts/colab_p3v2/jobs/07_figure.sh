#!/usr/bin/env bash
# R1 7단계: 그림 장면을 규칙으로 고르고(scripts/p3_pick_fig_scene.py) 후보를 다시 만든 뒤 Isaac Sim RTX로 렌더한다.
set -euo pipefail
source /content/w/env.sh
export P3_COLLISION=fingers
INFO=$($PY scripts/p3_pick_fig_scene.py results/p3v2)
SC=$(printf '%s' "$INFO" | $PY -c "import sys,json; print(json.loads(sys.stdin.read())['scene'])")
MAIN=$(printf '%s' "$INFO" | $PY -c "import sys,json; print(json.loads(sys.stdin.read())['main_cfg'])")
echo "scene=$SC main_cfg=$MAIN"
$PY sim/p3/fig_candidates.py --scenes ood_test:$SC --cfgs "$MAIN" twohead single --plan results/p3v2/frozen_plan.json --data ../data/p3v2 \
  --runs ../runs/p3v2 --res results/p3v2 --self-matrix ../runs/p3v2_probe/self_matrix.json --out results/p3v2/fig_candidates.json
mkdir -p results/p3v2/render
$PY sim/p3/isaac_figure.py --cands results/p3v2/fig_candidates.json --methods "$MAIN" twohead rrt --out results/p3v2/render > ../logs/render.txt 2>&1 || echo "render rc=$?"
ls -la results/p3v2/render
n=$(ls results/p3v2/render/*.png 2>/dev/null | wc -l); [ "$n" -ge 3 ] || { grep -a -i "error\|fail" ../logs/render.txt | grep -v -i neuray | tail -20; exit 5; }
echo JOB07_OK
