"""P3 준비 점검: Isaac Sim에서 7자유도 Franka의 비접촉 장애물 회피 도달.

계획서 10.3절 P3(7자유도 로봇팔의 비접촉 도달)를 실제 로봇 없이 Isaac Sim으로 진행할 수 있는지 확인한다.
과제 필수 범위(2D E0~E4)가 아니고, 후속 연구가 쓸 시뮬레이션 기반을 점검하는 용도다.

장면: 바닥 위 Franka, 로봇 앞을 좌우로 가르는 벽(직육면체) 하나.
절차: 벽의 한쪽(y > 0)에서 시작해 반대쪽(y < 0) 목표 지점까지 손끝을 옮긴다.
  1) 벽이 없다고 가정한 직선 관절 보간이 벽과 겹치는지 확인한다(재계획이 필요한 상황인지).
  2) Lula RRT가 벽을 알고 관절 공간 경로를 만든다.
  3) 그 경로를 물리 시뮬레이션에서 관절 위치 명령으로 실행하고, 매 단계 PhysX overlap 질의로
     로봇 충돌체가 벽(여유 margin만큼 키운 상자)과 겹치는지 기록한다.
결과는 JSON 한 개로 저장한다.

사용법(서버): sim/isaac_python.sh sim/isaac_franka_smoke.py --out results/p3/smoke.json
"""
import argparse
import json
import time

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--margin", type=float, default=0.01, help="겹침 검사에 쓰는 벽 팽창량(m)")
parser.add_argument("--seed", type=int, default=7)
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import carb  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import FixedCuboid  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from isaacsim.robot.manipulators.examples.franka import Franka  # noqa: E402
from isaacsim.robot_motion.motion_generation import PathPlannerVisualizer, interface_config_loader  # noqa: E402
from isaacsim.robot_motion.motion_generation.lula import RRT  # noqa: E402
from isaacsim.robot_motion.motion_generation.lula.kinematics import LulaKinematicsSolver  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402

t0 = time.perf_counter()
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 30.0)
world.scene.add_default_ground_plane()
franka = world.scene.add(Franka(prim_path="/World/Franka", name="franka"))
WALL_POS = np.array([0.50, 0.0, 0.25])
WALL_SIZE = np.array([0.30, 0.04, 0.50])          # x 폭, y 두께, z 높이(m). 윗면 z = 0.50
wall = world.scene.add(FixedCuboid(prim_path="/World/Wall", name="wall", position=WALL_POS,
                                   scale=WALL_SIZE, color=np.array([0.8, 0.2, 0.2])))
world.reset()

cfg = interface_config_loader.load_supported_path_planner_config("Franka", "RRT")
rrt = RRT(**cfg)
rrt.set_random_seed(args.seed)
rrt.add_obstacle(wall)
rrt.update_world()
kin_cfg = interface_config_loader.load_supported_lula_kinematics_solver_config("Franka")
ik = LulaKinematicsSolver(**kin_cfg)
ee_frame = cfg["end_effector_frame_name"]
active = rrt.get_active_joints()
dof_names = list(franka.dof_names)
idx = [dof_names.index(n) for n in active]

DOWN = np.array([0.0, 1.0, 0.0, 0.0])             # 손끝이 아래를 보는 자세(w, x, y, z)
START_EE = np.array([0.50, 0.25, 0.30])
GOAL_EE = np.array([0.50, -0.25, 0.30])
seed_q = franka.get_joint_positions()[idx]
q_start, ok_s = ik.compute_inverse_kinematics(ee_frame, START_EE, DOWN, seed_q)
q_goal, ok_g = ik.compute_inverse_kinematics(ee_frame, GOAL_EE, DOWN, q_start)
report = {"isaac_sim": open("/workspace/mart_team2/isaac-sim/VERSION").read().strip(),
          "wall": {"position": WALL_POS.tolist(), "size": WALL_SIZE.tolist()}, "margin": args.margin,
          "ee_frame": ee_frame, "active_joints": active, "ik_ok": [bool(ok_s), bool(ok_g)],
          "start_ee": START_EE.tolist(), "goal_ee": GOAL_EE.tolist()}

sq = get_physx_scene_query_interface()
half = carb.Float3(*(WALL_SIZE / 2 + args.margin).tolist())
centre = carb.Float3(*WALL_POS.tolist())
rot = carb.Float4(0.0, 0.0, 0.0, 1.0)


def robot_hits():
    """벽을 margin만큼 키운 상자와 겹치는 로봇 충돌체 경로 목록."""
    found = []

    def cb(hit):
        path = str(hit.collision)
        if path.startswith("/World/Franka"):
            found.append(path)
        return True

    sq.overlap_box(half, centre, rot, cb, False)
    return found


def put(q):
    """관절을 q로 바로 옮기고 물리 한 단계를 진행한다(질의용 자세 배치)."""
    full = franka.get_joint_positions()
    full[idx] = q
    franka.set_joint_positions(full)
    franka.set_joint_velocities(np.zeros_like(full))
    world.step(render=False)


# 1) 벽을 모르는 직선 관절 보간(기존 계획에 해당)이 벽과 겹치는지
straight_hits = 0
for a in np.linspace(0.0, 1.0, 41):
    put((1 - a) * q_start + a * q_goal)
    straight_hits += bool(robot_hits())
report["straight_interp_hit_frames"] = straight_hits

# 2) Lula RRT 계획
put(q_start)
rrt.set_cspace_target(q_goal)
t_plan = time.perf_counter()
plan = rrt.compute_path(q_start, np.array([]))
report["rrt_seconds"] = round(time.perf_counter() - t_plan, 3)
report["rrt_found"] = plan is not None
if plan is not None:
    viz = PathPlannerVisualizer(franka, rrt)
    dense = viz.interpolate_path(plan, max_cspace_dist=0.01)
    report["rrt_waypoints"] = int(len(plan))
    report["dense_waypoints"] = int(len(dense))
    # 3) 물리 실행: 관절 위치 명령을 보내고 매 단계 겹침과 손끝 높이를 기록
    put(q_start)
    for _ in range(60):
        franka.apply_action(ArticulationAction(joint_positions=q_start, joint_indices=np.array(idx)))
        world.step(render=False)
    hit_steps, hit_paths, ee_track, steps = 0, set(), [], 0
    for q in list(dense) + [dense[-1]] * 120:
        franka.apply_action(ArticulationAction(joint_positions=q, joint_indices=np.array(idx)))
        world.step(render=False)
        steps += 1
        h = robot_hits()
        hit_steps += bool(h)
        hit_paths.update(h)
        pos, _ = ik.compute_forward_kinematics(ee_frame, franka.get_joint_positions()[idx])
        ee_track.append(np.asarray(pos).tolist())
    ee = np.array(ee_track)
    report.update({"exec_steps": steps, "exec_hit_steps": hit_steps, "exec_hit_colliders": sorted(hit_paths),
                   "final_ee": ee[-1].tolist(), "final_ee_error_m": float(np.linalg.norm(ee[-1] - GOAL_EE)),
                   "max_ee_z": float(ee[:, 2].max()),
                   "tracking_error_rad": float(np.abs(franka.get_joint_positions()[idx] - q_goal).max())})
report["wall_seconds"] = round(time.perf_counter() - t0, 1)
report["pass"] = bool(report["rrt_found"] and report.get("exec_hit_steps", 1) == 0
                      and report.get("final_ee_error_m", 1.0) < 0.02 and straight_hits > 0)
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=1)
print("P3_SMOKE", json.dumps({k: report[k] for k in ("pass", "ik_ok", "straight_interp_hit_frames", "rrt_found",
                                                     "rrt_seconds") if k in report}), flush=True)
for k in ("exec_hit_steps", "final_ee_error_m", "max_ee_z", "tracking_error_rad", "wall_seconds"):
    print(k, report.get(k), flush=True)
app.close()
