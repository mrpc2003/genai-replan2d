#!/usr/bin/env bash
# R1 4단계: 체크포인트 선택 → val(4개 방법, GPU 단독, 단일 스레드 RRT) → 구성 동결. test는 05에서 한 번만 연다.
set -euo pipefail
source /content/w/env.sh
export P3_COLLISION=fingers
A="--data ../data/p3v2 --runs ../runs/p3v2 --self-matrix ../runs/p3v2_probe/self_matrix.json --out results/p3v2 --device cuda:0"
echo "GPU 사용 프로세스(비어 있어야 함):"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
{ lscpu | grep -E "Model name|^CPU\(s\)"; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader; $PY -c "import torch,sys; print(sys.version.split()[0], torch.__version__)"; } > results/p3v2/host_info.txt
$PY sim/p3/p3_exp.py --stage select $A
$PY sim/p3/p3_exp.py --stage val $A
$PY sim/p3/p3_exp.py --stage freeze $A
sha256sum results/p3v2/frozen_plan.json | cut -d' ' -f1 > results/p3v2/frozen_plan.sha256
sha256sum sim/p3/franka_descriptor_fingers.yaml ../runs/p3v2_probe/self_matrix.json > results/p3v2/collision_model_sha256.txt
cp ../runs/p3v2_probe/self_matrix.json results/p3v2/self_matrix.json
for k in ddpm single twohead; do for s in 11 29 47; do mkdir -p results/p3v2/val_log; cp ../runs/p3v2/${k}_s$s/val_log.jsonl results/p3v2/val_log/${k}_s$s.jsonl; done; done
cat results/p3v2/frozen_plan.sha256
echo JOB04_OK
