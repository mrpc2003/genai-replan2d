#!/usr/bin/env bash
# R1 1단계: Isaac 손가락 기본값 → 손가락 구 설정 파일 → Lula 대조·자기충돌 표 → v1 재생 경로 대조. 모델·test는 건드리지 않는다.
set -euo pipefail
source /content/w/env.sh
mkdir -p results/p3v2 ../runs/p3v2_probe
EX=$P3_ISAAC_EXTS
MG=$EX/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka
echo "== 설치본 설정 파일과 v1 서버 파일 비교(같아야 v1과 같은 로봇 모델)"
sha256sum "$MG/rmpflow/robot_descriptor.yaml" ../v1ref/robot_descriptor.yaml "$MG/lula_franka_gen.urdf" ../v1ref/lula_franka_gen.urdf
STL=$(find /content/isv/lib/python3.11/site-packages/isaacsim -path "*franka_description/meshes/collision/finger.stl" 2>/dev/null | head -1 || true)
echo "STL=$STL"
if [ -n "$STL" ]; then sha256sum "$STL" ../v1ref/finger.stl; else STL=../v1ref/finger.stl; fi
echo "== Isaac 손가락 기본값"
$PY sim/p3/isaac_replay.py --print-fingers --paths results/p3/test_paths.jsonl.gz --data ../v1ref/test.npz \
  --out /dev/null > ../logs/fingers_isaac.txt 2>&1 || echo "isaac rc=$?"
grep -a "P3_FINGERS" ../logs/fingers_isaac.txt || { grep -a -i "error\|segmentation\|vulkan" ../logs/fingers_isaac.txt | grep -v neuray | tail -20; exit 3; }
F=$(grep -a P3_FINGERS ../logs/fingers_isaac.txt | tail -1 | /content/isv/bin/python -c \
  "import sys,json; v=json.loads(sys.stdin.read().split(' ',1)[1]); assert abs(v[0]-v[1])<1e-4, v; print(f'{v[0]:.4f}')")
echo "finger_open=$F"
$PY sim/p3/make_finger_descriptor.py --src "$MG/rmpflow/robot_descriptor.yaml" --stl "$STL" --finger-open "$F" \
  --out sim/p3/franka_descriptor_fingers.yaml | tee results/p3v2/finger_descriptor.json
echo "== v2 check_env(구 대응·Lula 대조·자기충돌 표)"
P3_COLLISION=fingers $PY sim/p3/check_env.py ../runs/p3v2_probe 20000
cp ../runs/p3v2_probe/check_env.json results/p3v2/check_env.json
echo "== v1 기구학 재생 경로 대조"
P3_COLLISION=fingers $PY sim/p3/check_fingers_v1.py --v1 results/p3 --data ../v1ref \
  --self-matrix ../runs/p3v2_probe/self_matrix.json --out results/p3v2/check_fingers_v1.json
echo JOB01_OK
