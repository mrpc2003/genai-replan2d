"""Lula IK·시간 배분·RRT API 확인(서버, sim/isaac_python.sh로 실행)."""
import sys
import time

S = "/workspace/mart_team2/isaac-sim/exts"
sys.path.insert(0, f"{S}/isaacsim.robot_motion.lula/pip_prebundle")
import lula  # noqa: E402
import numpy as np  # noqa: E402

F = f"{S}/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka"
P = f"{S}/isaacsim.robot_motion.motion_generation/path_planner_configs/franka/rrt/franka_planner_config.yaml"
robot = lula.load_robot(f"{F}/rmpflow/robot_descriptor.yaml", f"{F}/lula_franka_gen.urdf")
kin = robot.kinematics()
print("frames", kin.frame_names())
cfg = lula.CyclicCoordDescentIkConfig()
print("ikcfg", [n for n in dir(cfg) if not n.startswith("_")])
q0 = np.array([0.0, -1.3, 0.0, -2.87, 0.0, 2.0, 0.75])
R = np.diag([1.0, -1.0, -1.0])
for frame in ("right_gripper", "panda_hand", "panda_rightfingertip"):
    p = kin.pose(q0, frame)
    print(frame, np.round(p.translation, 4).tolist(), np.round(p.rotation.matrix(), 3).tolist())
target = lula.Pose3(lula.Rotation3(R), np.array([0.5, -0.3, 0.25]))
cfg.cspace_seeds = [q0]
t = time.perf_counter()
res = lula.compute_ik_ccd(kin, target, "right_gripper", cfg)
print("ik s", round(time.perf_counter() - t, 5), [n for n in dir(res) if not n.startswith("_")])
print("ik", res.success, np.round(res.cspace_position, 3).tolist(), res.position_error, res.z_axis_orientation_error)
lim = [kin.c_space_coord_limits(i) for i in range(7)]
print("limits", [(round(l.lower, 4), round(l.upper, 4)) for l in lim])
print("vel", [kin.c_space_coord_velocity_limit(i) for i in range(7)])
print("acc", [kin.c_space_coord_acceleration_limit(i) if kin.has_c_space_acceleration_limit(i) else None for i in range(7)])
print("jerk", [kin.c_space_coord_jerk_limit(i) if kin.has_c_space_jerk_limit(i) else None for i in range(7)])
tg = lula.create_c_space_trajectory_generator(kin)
print("modes", [n for n in dir(lula.CSpaceTrajectoryGenerator.InterpolationMode) if not n.startswith("_")])
wp = np.stack([q0 + a * np.array([0.8, 0.4, 0, 0.6, 0, 0, 0]) for a in np.linspace(0, 1, 6)])
wp[2] += np.array([0, 0.3, 0, 0, 0, 0, 0])
t = time.perf_counter()
traj = tg.generate_trajectory(list(wp))
print("gen s", round(time.perf_counter() - t, 5), traj is not None)
if traj is not None:
    d = traj.domain()
    print("  domain", d.lower, d.upper)
    ts = np.linspace(d.lower, d.upper, 400)
    qs = np.stack([traj.eval(x, 0) for x in ts])
    dense = np.concatenate([np.linspace(0, 1, 200)[:, None] * (wp[i + 1] - wp[i]) + wp[i] for i in range(len(wp) - 1)])
    dev = max(np.min(np.linalg.norm(dense - q, axis=1)) for q in qs)
    print("  max dev from piecewise line (rad)", round(float(dev), 5))
world = lula.create_world()
cube = lula.create_obstacle(lula.Obstacle.Type.CUBE)
cube.set_attribute(lula.Obstacle.Attribute.SIDE_LENGTHS, np.array([0.3, 0.1, 0.5]))
h = world.add_obstacle(cube, lula.Pose3.from_translation(np.array([0.5, 0.0, 0.25])))
view = world.add_world_view()
mp = lula.create_motion_planner(P, robot, view)
qa = lula.compute_ik_ccd(kin, lula.Pose3(lula.Rotation3(R), np.array([0.5, -0.3, 0.2])), "right_gripper", cfg).cspace_position
qb = lula.compute_ik_ccd(kin, lula.Pose3(lula.Rotation3(R), np.array([0.5, 0.3, 0.2])), "right_gripper", cfg).cspace_position
print("qa", np.round(qa, 3).tolist(), "qb", np.round(qb, 3).tolist())
for seed in (1, 2, 3):
    mp.set_param("seed", seed)
    t = time.perf_counter()
    r = mp.plan_to_cspace_target(qa, qb)
    print("rrt seed", seed, "s", round(time.perf_counter() - t, 4), r.path_found, len(r.path), [n for n in dir(r) if not n.startswith("_")])
    if r.path_found:
        print("  interp", len(r.interpolated_path) if hasattr(r, "interpolated_path") else None)
# 장애물 이동·크기 변경 후 질의
insp = lula.create_robot_world_inspector(robot, view)
print("world api", [n for n in dir(world) if not n.startswith("_")])
print("sphere order check:", insp.num_collision_spheres())
