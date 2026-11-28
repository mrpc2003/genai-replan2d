#!/usr/bin/env bash
# Colab G4 R1 전체 자동 파이프라인(setsid 분리 실행).
# 단계: setup -> 00_torch -> 01_fingers -> 02_data -> 03_train -> 04_val -> 05_test -> 06_replay -> 07_figure
set -uo pipefail
W=/content/w
mkdir -p "$W/logs" "$W/done" "$W/runs/p3v2_probe" "$W/project/results/p3v2"
T0=$(date +%s)

status() {
  local now=$(date +%s)
  printf '%s (%ss) %s\n' "$(date +%H:%M:%S)" "$((now - T0))" "$*" | tee "$W/STATUS"
}

do_sync() {
  python3 - <<'PY' || true
import glob, os, tarfile
W = "/content/w"
tmp = f"{W}/sync.tmp.tgz"
with tarfile.open(tmp, "w:gz") as t:
    pats = [
        f"{W}/STATUS", f"{W}/ALL_DONE", f"{W}/FAILED", f"{W}/master.log",
        f"{W}/logs", f"{W}/done", f"{W}/project/results/p3v2",
        f"{W}/runs/p3v2_probe",
        f"{W}/project/sim/p3/franka_descriptor_fingers.yaml",
    ]
    pats += glob.glob(f"{W}/runs/p3v2/*.log") + glob.glob(f"{W}/runs/p3v2/*/val_log.jsonl")
    pats += glob.glob(f"{W}/data/p3v2/*.json")
    for p in pats:
        if os.path.exists(p):
            t.add(p, arcname=os.path.relpath(p, W))
os.replace(tmp, f"{W}/sync.tgz")
PY
}

# 90초마다 백그라운드 동기화
(while [ ! -f "$W/STOP_BG_SYNC" ]; do sleep 90; do_sync; done) &
SYNC_PID=$!
cleanup() {
  touch "$W/STOP_BG_SYNC"
  kill "$SYNC_PID" 2>/dev/null || true
  do_sync
}
trap cleanup EXIT

fail() {
  local st=$1 rc=$2
  echo "$st rc=$rc" > "$W/FAILED"
  status "FAILED $st rc=$rc"
  do_sync
  exit "$rc"
}

status "STAGE setup: gpu & env"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; nproc; free -g | sed -n 2p; df -h /content | tail -1

if [ ! -x /content/isv/bin/python ]; then
  pip install -q uv || fail setup_uv $?
  uv python install 3.11 || fail setup_py311 $?
  uv venv -q -p 3.11 /content/isv || fail setup_venv $?
  uv pip install -q --python /content/isv/bin/python 'isaacsim[all,extscache]==5.1.0' \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match || fail setup_isaac $?
fi

apt-get -qq update > /dev/null 2>&1 || true
apt-get -qq install -y libglu1-mesa vulkan-tools libxt6 > /dev/null 2>&1 || fail setup_apt $?
echo /usr/lib64-nvidia > /etc/ld.so.conf.d/zz-nvidia.conf && ldconfig
mkdir -p /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
printf '%s' '{"file_format_version":"1.0.1","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
printf '%s' '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

cat > "$W/env.sh" <<'ENVEOF'
export PY=/content/isv/bin/python
export P3_ISAAC_EXTS=/content/isv/lib/python3.11/site-packages/isaacsim/exts
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_DIRS=/usr/share/glvnd/egl_vendor.d
export PYTHONUNBUFFERED=1
cd /content/w/project
ENVEOF

run_stage() {
  local name=$1
  status "RUNNING $name"
  do_sync
  bash "$W/jobs/$name" > "$W/logs/$name.log" 2>&1
  local rc=$?
  echo "$rc" > "$W/done/$name"
  do_sync
  if [ "$rc" -ne 0 ]; then
    fail "$name" "$rc"
  fi
  status "DONE $name rc=0"
}

run_stage 00_torch.sh
run_stage 01_fingers.sh
run_stage 02_data.sh
run_stage 03_train.sh
run_stage 04_val.sh

# 04_val 완료 직후 선택된 9개 체크포인트와 데이터셋을 안전 백업 번들로 묶는다.
status "PACKING selected checkpoints backup"
python3 - <<'PY' || true
import json, os, tarfile
W = "/content/w"
plan = json.load(open(f"{W}/project/results/p3v2/frozen_plan.json"))
tmp = f"{W}/ckpts_selected.tmp.tgz"
with tarfile.open(tmp, "w:gz") as t:
    for kind, info in plan["checkpoints"].items():
        u = info["update"]
        for s in (11, 29, 47):
            p = f"{W}/runs/p3v2/{kind}_s{s}/ckpt_{u:06d}.pt"
            if os.path.exists(p):
                t.add(p, arcname=os.path.relpath(p, W))
    for fn in ("val.npz", "test.npz", "ood_test.npz", "manifest.json"):
        p = f"{W}/data/p3v2/{fn}"
        if os.path.exists(p):
            t.add(p, arcname=os.path.relpath(p, W))
os.replace(tmp, f"{W}/ckpts_selected.tgz")
print("CKPTS_PACKED", os.path.getsize(f"{W}/ckpts_selected.tgz"))
PY
do_sync

run_stage 05_test.sh
run_stage 06_replay.sh
run_stage 07_figure.sh

echo "OK $(date +%H:%M:%S)" > "$W/ALL_DONE"
status "ALL_DONE"
do_sync
