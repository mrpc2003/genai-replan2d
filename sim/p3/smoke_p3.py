"""P3 파이프라인 점검: 데이터 적재, 시범 재판정, 무작위 모델 후보 판정, RRT 몇 장면."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import env  # noqa: E402
import p3data  # noqa: E402
import p3eval  # noqa: E402
from replan2d.diffusion import cosine_schedule  # noqa: E402
from train_p3 import build  # noqa: E402

data, sm, n_rrt = sys.argv[1], sys.argv[2], int(sys.argv[3])
arm = env.Arm(sm, device="cuda")
va = p3data.P3Set(Path(data) / "val.npz", arm)
out = {"n_val": va.n}
# 1) 저장된 시범을 정규화 왕복 후 다시 판정
z = va.z[va.has]
idx = torch.nonzero(va.has)
W = torch.stack([p3data.z_to_paths_t(arm, z[k:k + 1].cuda(), va.raw["qs"][i], va.raw["qg"][i])[0]
                 for k, (i, _) in enumerate(idx.tolist())])
bx = torch.as_tensor(va.raw["box"][idx[:, 0].numpy()], device="cuda")
v, tags, clear, length = arm.check_paths(W, bx)
modes = arm.route_mode(W, bx)
want = ["over" if j == 0 else "near" for j in idx[:, 1].tolist()]
out["demo_recheck_valid"] = float(v.float().mean())
out["demo_mode_match"] = float(np.mean([a == b for a, b in zip(modes, want)]))
out["demo_len_mean"] = float(length.mean())
# 2) 무작위 초기화 모델로 val_success 경로 점검
sched = cosine_schedule(64)
for kind in ("ddpm", "single", "twohead"):
    m = build(kind).cuda().eval()
    t0 = time.time()
    out[f"rand_{kind}"] = p3eval.val_success(arm, m, kind, va, sched, torch.device("cuda"))
    out[f"rand_{kind}_sec"] = round(time.time() - t0, 2)
# 3) 계획 함수 한 번(모델) 지연
m = build("ddpm").cuda().eval()
mp = p3eval.ModelPlanner(arm, "ddpm", m, sched, K=4)
sc = {k: va.raw[k][0] for k in ("qs", "qg", "box", "scene_id")}
sc["scene_id"] = str(sc["scene_id"])
for _ in range(3):
    mp.plan(sc)
ts = [mp.plan(sc)[0]["total_ms"] for _ in range(10)]
out["ddpm64_k4_plan_ms_median"] = float(np.median(ts))
# 4) RRT 몇 장면
cpu_arm = env.Arm(sm, device="cpu")
rrt = p3eval.RRTPlanner(cpu_arm, max_ms=1000.0)
recs = []
for i in range(n_rrt):
    sc = {k: va.raw[k][i] for k in ("qs", "qg", "box", "scene_id")}
    sc["scene_id"] = str(sc["scene_id"])
    r, P = rrt.plan(sc)
    recs.append(r)
out["rrt_success"] = float(np.mean([r["success"] for r in recs]))
out["rrt_ms_median"] = float(np.median([r["total_ms"] for r in recs]))
out["rrt_tries_mean"] = float(np.mean([r.get("tries", 0) for r in recs]))
out["rrt_modes"] = {m: sum(r.get("selected_mode") == m for r in recs) for m in ("over", "near", "other")}
fails = {}
for r in recs:
    for t in r.get("fail_tags", []):
        fails[t] = fails.get(t, 0) + 1
out["rrt_fail_tags"] = fails
print(json.dumps(out, ensure_ascii=False))
