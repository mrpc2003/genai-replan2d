#!/usr/bin/env bash
# R1 6단계: test 경로를 Isaac Sim에서 물리·기구학 두 방식으로 재생(4개 동시). 손가락 위치가 충돌 모델 값(0 m)과 다르면 멈춘다.
# Isaac은 결과를 쓴 뒤 종료 단계에서 비정상 종료(rc 139)할 수 있어, 종료 코드 대신 결과 파일로 성공을 판정한다.
set -uo pipefail
source /content/w/env.sh
FO=$(/content/isv/bin/python -c "import yaml; d=yaml.safe_load(open('sim/p3/franka_descriptor_fingers.yaml')); print([r['value'] for r in d['cspace_to_urdf_rules'] if r['name']=='panda_finger_joint1'][0])")
echo "finger=$FO"
run() {
  local sp=$1 mode=$2 tag=$3
  $PY sim/p3/isaac_replay.py --paths results/p3v2/${sp}_paths.jsonl.gz --data ../data/p3v2/${sp}.npz \
    --out results/p3v2/replay_${tag}${sp}.json --mode $mode --expect-finger "$FO" > ../logs/replay_${tag}${sp}.txt 2>&1
  echo "$sp $mode rc=$?"; grep -a "P3_FINGERS\|P3_REPLAY" ../logs/replay_${tag}${sp}.txt | cut -c1-400
}
run test physics "" &
sleep 15
run ood_test physics "" &
sleep 15
run test kinematic kin_ &
sleep 15
run ood_test kinematic kin_ &
wait
ok=1; for f in replay_test replay_ood_test replay_kin_test replay_kin_ood_test; do [ -s results/p3v2/$f.json ] || { echo "없음 $f"; ok=0; }; done
[ $ok = 1 ] || exit 4
$PY scripts/p3_replay_table.py results/p3v2
echo JOB06_OK
