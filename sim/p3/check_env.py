"""env.py 점검: 구 대응, 묶음 FK와 Lula 일치, 장애물 거리, 자기충돌 행렬, 검사기 속도.

사용: bash sim/isaac_python.sh sim/p3/check_env.py <출력 폴더> [무작위 자세 수]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import env  # noqa: E402

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
n_self = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
report = {}
arm = env.Arm(device="cpu")
rng = np.random.default_rng(7)
Q = arm.lower + rng.uniform(0, 1, (2000, 7)) * (arm.upper - arm.lower)
# 1) 묶음 FK 구 위치와 Lula 구 위치
P = arm.fk.spheres(Q).numpy()
L = np.stack([arm.lula_spheres(q) for q in Q])
report["sphere_pos_max_err_m"] = float(np.abs(P - L).max())
E = arm.fk.ee(Q).numpy()
EL = np.stack([arm.ee(q) for q in Q])
report["ee_pos_max_err_m"] = float(np.abs(E - EL).max())
# 2) 장애물 거리: Lula 직육면체 장애물과 비교
box = (0.40, 0.60, -0.06, 0.06, 0.35)
world = env.lula.create_world()
cube = env.lula.create_obstacle(env.lula.Obstacle.Type.CUBE)
x1, x2, y1, y2, h = box
cube.set_attribute(env.lula.Obstacle.Attribute.SIDE_LENGTHS, np.array([x2 - x1, y2 - y1, h]))
handle = world.add_obstacle(cube, env.lula.Pose3.from_translation(np.array([(x1 + x2) / 2, (y1 + y2) / 2, h / 2])))
view = world.add_world_view()
insp = env.lula.create_robot_world_inspector(arm.robot, view)
mine = (env.box_sdf_t(torch.tensor(P[:300]), box) - arm.radii).numpy()
lula_d = np.array([[insp.distance_to_obstacle(handle, s, q) for s in range(P.shape[1])] for q in Q[:300]])
report["obstacle_dist_max_err_m"] = float(np.abs(mine - lula_d).max())
report["obstacle_dist_max_err_m_outside"] = float(np.abs(mine - lula_d)[lula_d > 0].max())
report["lula_collision_agree"] = float(np.mean((mine.min(1) < 0) == np.array([insp.in_collision_with_obstacle(q) for q in Q[:300]])))
# 3) 자기충돌 행렬
t = time.perf_counter()
m = arm.build_self_matrix(n_samples=n_self)
report["self_matrix_seconds"] = time.perf_counter() - t
report["self_enabled_pairs"] = len(m["enabled_link_pairs"])
(out_dir / "self_matrix.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
arm.set_self_pairs(m["enabled_link_pairs"])
f, c = arm.config_flags(arm.default_q[None], box)
report["default_flags"] = {k: bool(v[0]) for k, v in f.items()}
f, c = arm.config_flags(Q, box)
report["random_flag_rates"] = {k: float(v.double().mean()) for k, v in f.items()}
# 4) 경로 검사 속도(CPU, GPU)
qa = arm.ik([0.5, -0.3, 0.15], [arm.default_q])
qb = arm.ik([0.5, 0.3, 0.15], [arm.default_q])
W = np.linspace(qa, qb, env.H)[None].repeat(8, 0) + rng.normal(0, 0.05, (8, env.H, 7))
W[:, 0], W[:, -1] = qa, qb
for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
    a2 = env.Arm(out_dir / "self_matrix.json", device=dev)
    for _ in range(3):
        a2.check_paths(W, box)
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        v, tags, clr, ln = a2.check_paths(W, box)
        if dev == "cuda":
            torch.cuda.synchronize()
    report[f"check_8paths_ms_{dev}"] = (time.perf_counter() - t) / 20 * 1000
    report[f"check_valid_{dev}"] = v.cpu().tolist()
    report[f"check_tags_{dev}"] = tags.cpu().int().tolist()
    report[f"modes_{dev}"] = a2.route_mode(W, box)
    D, n = a2.densify_batch(W)
    report[f"dense_points_{dev}"] = int(D.shape[1])
# 5) IK
ik = {}
for y in (-0.3, 0.3):
    for z in (0.1, 0.2, 0.3):
        q = arm.ik([0.5, y, z], [arm.default_q])
        ik[f"{y},{z}"] = None if q is None else float(np.abs(arm.ee(q) - np.array([0.5, y, z])).max())
report["ik_pos_err"] = ik
print(json.dumps(report, ensure_ascii=False, indent=1))
(out_dir / "check_env.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
