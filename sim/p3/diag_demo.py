"""시범 생성 실패 원인 집계(임시 진단)."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import env  # noqa: E402
import scenes  # noqa: E402

arm = env.Arm(sys.argv[1])
rng = np.random.default_rng(5)
why = {"over": Counter(), "near": Counter()}
n = 0
while n < int(sys.argv[2]):
    start, goal, box = scenes.sample_raw(rng)
    qs = arm.ik(start, [arm.default_q])
    qg = None if qs is None else arm.ik(goal, [qs])
    if qs is None or qg is None:
        continue
    line = np.linspace(qs, qg, env.H)[None]
    v, tags, _, _ = arm.check_paths(line, box)
    if bool(v[0]) or not bool(tags[0, 2]):
        continue
    n += 1
    for mode in ("over", "near"):
        ladder = scenes.OVER_CLEAR if mode == "over" else scenes.NEAR_CLEAR
        res = []
        for c in ladder:
            chain = [qs]
            bad = None
            for k, p in enumerate(scenes._waypoints(mode, start, goal, box, c)):
                q = arm.ik(p, [chain[-1]])
                if q is None:
                    q2 = arm.ik(p, [chain[-1]], buffer=0.0)
                    bad = f"ik{k}" + ("_limitbuf" if q2 is not None else "")
                    break
                chain.append(q)
            if bad is None:
                chain.append(qg)
                W = env.polyline_to_h(chain)
                vv, tt, cl, _ = arm.check_paths(W[None], box)
                if bool(vv[0]):
                    m = arm.route_mode(W[None], box)[0]
                    bad = "ok" if m == mode else f"mode_{m}"
                else:
                    bad = "+".join(t for t, f in zip(env.TAGS, tt[0].tolist()) if f)
            res.append(bad)
            if bad == "ok":
                break
        why[mode]["ok" if res[-1] == "ok" else "fail:" + res[0]] += 1
        if mode == "near" and res[-1] != "ok" and n <= 12:
            print("near fail", np.round(box, 3).tolist(), np.round(start, 2).tolist(), np.round(goal, 2).tolist(), res)
print({m: dict(c) for m, c in why.items()})
