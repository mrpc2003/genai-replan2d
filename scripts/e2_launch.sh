#!/usr/bin/env bash
# E2 본 학습 실행기(서버). project/ 에서 실행한다.
# GPU 0: DDPM 세 시드, GPU 1: 단일·두 후보 MLP 세 시드씩(계획서 9.1절 배정).
# 이 서버의 torch는 OMP_NUM_THREADS를 따르지 않아(기본 32 스레드) 9개 동시 실행 시 CPU 경합이 생긴다.
# 그래서 실행마다 --threads로 스레드 수를 직접 정한다(결과에는 영향 없음).
# 학습이 끝나면 val 체크포인트 평가와 선택 보고서까지 만든다. 로그는 ../logs/e2/.
set -uo pipefail
W=/workspace/mart_team2/genai-replan2d
export HOME=$W/home MPLBACKEND=Agg MPLCONFIGDIR=$W/home/.cache/mpl
PY=../.venv/bin/python
mkdir -p ../logs/e2 ../runs/e2
COMMON="--train ../data/train --val ../data/val --updates 400000 --ckpt-every 20000 --log-every 1000 --ema-decay 0.999 --threads 2"
pids=()
for s in 11 29 47; do
  $PY scripts/train.py --kind ddpm --seed $s $COMMON --out ../runs/e2/ddpm_s$s --device cuda:0 \
    > ../logs/e2/train_ddpm_s$s.log 2>&1 & pids+=($!)
  for k in single twohead; do
    $PY scripts/train.py --kind $k --seed $s $COMMON --out ../runs/e2/${k}_s$s --device cuda:1 \
      > ../logs/e2/train_${k}_s$s.log 2>&1 & pids+=($!)
  done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "train_done fail=$fail $(date -Is)"
[ "$fail" = 0 ] || exit 1
$PY scripts/e2_select.py --data ../data --runs ../runs/e2 --out results/e2 --device cuda:0 --kinds ddpm --threads 12 \
  > ../logs/e2/select_ddpm.log 2>&1 & a=$!
$PY scripts/e2_select.py --data ../data --runs ../runs/e2 --out results/e2 --device cuda:1 --kinds single twohead --threads 12 \
  > ../logs/e2/select_mlp.log 2>&1 & b=$!
wait $a; ra=$?; wait $b; rb=$?
echo "select_done rc=$ra,$rb $(date -Is)"
[ "$ra" = 0 ] && [ "$rb" = 0 ] || exit 1
$PY scripts/e2_select.py --runs ../runs/e2 --out results/e2 --report > ../logs/e2/report.log 2>&1
echo "report rc=$? $(date -Is)"
