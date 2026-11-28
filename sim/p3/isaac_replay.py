"""P3 Isaac Sim 재생 검증: 테스트에서 고른 관절 경로를 PhysX 물리로 실행하고 실제 충돌체 겹침을 잰다.

공통 검사기(충돌 구 근사)와 독립인 두 번째 판정이다. 장면마다 장애물 직육면체를 옮기고,
로봇을 시작 자세에 둔 뒤 경로를 0.005 rad 간격(--step-rad)으로 나눠 물리 단계(1/120 s)마다 한 점씩
관절 위치 명령으로 실행한다(--mode physics). --mode kinematic은 관절을 명령 자세에 바로 놓아 추종 오차 없이
경로 자체의 겹침만 잰다. 매 물리 단계에서 (a) 장애물 그대로, (b) 장애물을 여유 1 cm만큼 키운 상자와 로봇 충돌체의 겹침을 질의한다.
(b)의 키운 상자는 모서리가 각진 상자라서, 모서리 근처에서는 실제 거리 1~1.7 cm인 점도 겹침으로 센다(보수적).

사용법(서버): bash sim/isaac_python.sh sim/p3/isaac_replay.py --paths results/p3/test_paths.jsonl.gz \
              --data ../data/p3/test.npz --out results/p3/isaac_replay.json [--cfgs a b] [--limit N]
"""
import argparse
import gzip
import json
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument("--paths", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cfgs", nargs="*", default=None)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--margin", type=float, default=0.01)
ap.add_argument("--step-rad", type=float, default=0.005)
ap.add_argument("--print-fingers", action="store_true", help="기본 손가락 관절값만 출력하고 끝낸다")
ap.add_argument("--expect-finger", type=float, default=None,
                help="충돌 모델(설정 파일)의 손가락 고정값. 재생 시작 때 손가락 관절이 이 값과 1 mm 넘게 다르면 멈춘다")
ap.add_argument("--mode", choices=["kinematic", "physics"], default="physics",
                help="kinematic: 관절을 명령 자세에 바로 놓고 실제 충돌 메시 겹침만 잰다. physics: PD 위치 제어로 실행")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import carb  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import FixedCuboid  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from isaacsim.robot.manipulators.examples.franka import Franka  # noqa: E402
from isaacsim.robot_motion.motion_generation import interface_config_loader  # noqa: E402
from isaacsim.robot_motion.motion_generation.lula.kinematics import LulaKinematicsSolver  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402

d = np.load(args.data, allow_pickle=False)
scene = {str(s): i for i, s in enumerate(d["scene_id"])}
rows = []
with gzip.open(args.paths, "rt") as f:
    for line in f:
        r = json.loads(line)
        if args.cfgs and r["cfg"] not in args.cfgs:
            continue
        rows.append(r)
if args.limit:
    keep = sorted({r["scene_id"] for r in rows})[: args.limit]
    rows = [r for r in rows if r["scene_id"] in set(keep)]

world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 30.0)
world.scene.add_default_ground_plane()
franka = world.scene.add(Franka(prim_path="/World/Franka", name="franka"))
box_prim = world.scene.add(FixedCuboid(prim_path="/World/Box", name="box", position=np.array([2.0, 2.0, 0.5]),
                                       scale=np.array([0.1, 0.1, 0.1]), color=np.array([0.8, 0.2, 0.2])))
world.reset()
kin_cfg = interface_config_loader.load_supported_lula_kinematics_solver_config("Franka")
ik = LulaKinematicsSolver(**kin_cfg)
ee_frame = "right_gripper"
active = ik.get_joint_names()
dof_names = list(franka.dof_names)
idx = np.array([dof_names.index(n) for n in active])
fidx = np.array([dof_names.index(n) for n in ("panda_finger_joint1", "panda_finger_joint2")])
finger0 = franka.get_joint_positions()[fidx].astype(float)
print("P3_FINGERS", json.dumps(finger0.round(6).tolist()), flush=True)
if args.print_fingers:
    app.close()
    raise SystemExit(0)
if args.expect_finger is not None and np.abs(finger0 - args.expect_finger).max() > 1e-3:
    raise SystemExit(f"손가락 관절 {finger0.tolist()}이 충돌 모델 값 {args.expect_finger}와 다르다")
sq = get_physx_scene_query_interface()
ROT = carb.Float4(0.0, 0.0, 0.0, 1.0)


def hits(centre, half):
    found = []

    def cb(hit):
        p = str(hit.collision)
        if p.startswith("/World/Franka"):
            found.append(p)
        return True

    sq.overlap_box(carb.Float3(*half.tolist()), carb.Float3(*centre.tolist()), ROT, cb, False)
    return found


def put(q):
    full = franka.get_joint_positions()
    full[idx] = q
    franka.set_joint_positions(full)
    franka.set_joint_velocities(np.zeros_like(full))
    world.step(render=False)


def densify(P, step):
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.abs(b - a).max() / step)))
        for t in np.arange(1, n + 1) / n:
            out.append((1 - t) * a + t * b)
    return np.array(out)


t0 = time.perf_counter()
res = []
for k, r in enumerate(rows):
    i = scene[r["scene_id"]]
    x1, x2, y1, y2, h = [float(v) for v in d["box"][i]]
    size = np.array([x2 - x1, y2 - y1, h])
    centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2, h / 2])
    box_prim.set_local_scale(size)
    box_prim.set_world_pose(position=centre)
    P = np.asarray(r["path"], dtype=float)
    qs, qg = np.asarray(d["qs"][i], dtype=float), np.asarray(d["qg"][i], dtype=float)
    put(qs)
    for _ in range(30):
        franka.apply_action(ArticulationAction(joint_positions=qs, joint_indices=idx))
        world.step(render=False)
    dense = densify(P, args.step_rad)
    hit0 = hitm = hith = 0
    cols, colsm = set(), set()
    track = []
    settle = 120 if args.mode == "physics" else 0
    for q in list(dense) + [dense[-1]] * settle:
        if args.mode == "kinematic":
            franka.apply_action(ArticulationAction(joint_positions=q, joint_indices=idx))
            put(q)
        else:
            franka.apply_action(ArticulationAction(joint_positions=q, joint_indices=idx))
            world.step(render=False)
        a0 = hits(centre, size / 2)
        am = hits(centre, size / 2 + args.margin)
        ah = hits(centre, size / 2 + args.margin / 2) if am else []
        hit0 += bool(a0)
        hitm += bool(am)
        hith += bool(ah)
        cols.update(a0)
        colsm.update(am)
        track.append(np.abs(franka.get_joint_positions()[idx] - q).max())
    if args.mode == "kinematic":
        put(dense[-1])
    pos, _ = ik.compute_forward_kinematics(ee_frame, franka.get_joint_positions()[idx])
    gpos, _ = ik.compute_forward_kinematics(ee_frame, qg)
    res.append(dict(cfg=r["cfg"], seed=r["seed"], scene_id=r["scene_id"], steps=len(dense) + settle,
                    hit_steps=hit0, hit_steps_margin=hitm, hit_steps_half_margin=hith, hit_colliders=sorted(cols),
                    margin_colliders=sorted({c.split("/")[3] if c.count("/") >= 3 else c for c in colsm}),
                    final_ee_err_m=float(np.linalg.norm(np.asarray(pos) - np.asarray(gpos))),
                    finger_end=franka.get_joint_positions()[fidx].astype(float).round(5).tolist(),
                    max_track_err_rad=float(max(track[: len(dense)])) if track else None))
    if (k + 1) % 50 == 0:
        print(f"  {k + 1}/{len(rows)} {time.perf_counter() - t0:.0f}s", flush=True)

summary = {}
for c in sorted({x["cfg"] for x in res}):
    xs = [x for x in res if x["cfg"] == c]
    summary[c] = dict(n=len(xs), contact_free=float(np.mean([x["hit_steps"] == 0 for x in xs])),
                      margin_free=float(np.mean([x["hit_steps_margin"] == 0 for x in xs])),
                      half_margin_free=float(np.mean([x["hit_steps_half_margin"] == 0 for x in xs])),
                      final_ee_err_mm_median=float(np.median([x["final_ee_err_m"] for x in xs]) * 1e3),
                      final_ee_err_mm_max=float(np.max([x["final_ee_err_m"] for x in xs]) * 1e3),
                      reached_2cm=float(np.mean([x["final_ee_err_m"] < 0.02 for x in xs])),
                      track_err_rad_median=float(np.median([x["max_track_err_rad"] for x in xs])))


def isaac_version():
    for p in ("/workspace/mart_team2/isaac-sim/VERSION", f"{os.environ.get('ISAAC_PATH', '')}/VERSION"):
        if os.path.isfile(p):
            return open(p).read().strip()
    from importlib.metadata import version
    return "pip isaacsim " + version("isaacsim")


out = dict(isaac_sim=isaac_version(), finger_start=finger0.round(6).tolist(), mode=args.mode, margin=args.margin,
           step_rad=args.step_rad, physics_dt=1 / 120, seconds=round(time.perf_counter() - t0, 1),
           summary=summary, records=res)
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("P3_REPLAY", json.dumps(summary), flush=True)
app.close()
