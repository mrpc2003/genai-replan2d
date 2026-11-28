"""P3 장면과 시범 경로 생성.

장면: 손끝 시작점(y<0)과 목표점(y>0) 사이에 직육면체 장애물이 새로 나타나 이전 직선 관절 경로를 막는다.
시범: 위로 넘기(over)와 앞으로 돌아가기(near) 두 방식. 각 방식마다 여유 사다리에서 공통 검사기를
통과하는 가장 작은 여유를 고른다(2D와 같은 "가장 짧은 유효 시범" 원칙).
"""
import numpy as np

import env

OVER_CLEAR = (0.05, 0.08, 0.12, 0.17)   # 손끝이 장애물 윗면 위로 지나는 높이 여유(m)
NEAR_CLEAR = (0.06, 0.09, 0.13, 0.18)   # 손끝이 장애물 앞면 앞으로 지나는 거리 여유(m)
HAND_HALF = 0.10                        # 손 긴 축 반길이(진행 방향 여유)
RANGES = dict(xs=(0.40, 0.60), ys=(-0.40, -0.25), zs=(0.10, 0.30),
              xg=(0.40, 0.60), yg=(0.25, 0.40), zg=(0.10, 0.30),
              x1=(0.36, 0.50), depth=(0.08, 0.25), yc=(-0.05, 0.05), thick=(0.04, 0.14), h=(0.20, 0.55))


# OOD: 벽 두께(이동 방향 y 폭)만 학습 범위 밖으로 넓힌다. 2D E4의 OOD(장애물 폭 확대)와 같은 축이다.
OOD_RANGES = dict(RANGES, thick=(0.14, 0.22))


def sample_raw(rng, ranges=RANGES):
    u = {k: rng.uniform(*v) for k, v in ranges.items()}
    start = np.array([u["xs"], u["ys"], u["zs"]])
    goal = np.array([u["xg"], u["yg"], u["zg"]])
    box = (u["x1"], u["x1"] + u["depth"], u["yc"] - u["thick"] / 2, u["yc"] + u["thick"] / 2, u["h"])
    return start, goal, tuple(float(v) for v in box)


def _waypoints(mode, start, goal, box, c):
    x1, x2, y1, y2, h = box
    ya, yb = y1 - HAND_HALF - c, y2 + HAND_HALF + c
    ym = (y1 + y2) / 2

    def lerp_x(y):
        t = (y - start[1]) / (goal[1] - start[1])
        return start[0] + t * (goal[0] - start[0])

    if mode == "over":
        z = h + c
        ya, yb = max(ya, start[1]), min(yb, goal[1])
        return [np.array([lerp_x(ya), ya, max(z, start[2])]), np.array([lerp_x(ym), ym, z]),
                np.array([lerp_x(yb), yb, max(z, goal[2])])]
    xn = x1 - c
    zm = (start[2] + goal[2]) / 2
    ya, yb = max(y1 - HAND_HALF, start[1]), min(y2 + HAND_HALF, goal[1])
    return [np.array([min(xn, lerp_x(ya)), ya, zm]), np.array([xn, ym, zm]), np.array([min(xn, lerp_x(yb)), yb, zm])]


def make_demo(arm, mode, qs, qg, start, goal, box):
    """여유 사다리에서 유효한 가장 작은 여유의 시범 (H,7) 하나. 없으면 None."""
    ladder = OVER_CLEAR if mode == "over" else NEAR_CLEAR
    for c in ladder:
        qs_chain = [qs]
        ok = True
        for p in _waypoints(mode, start, goal, box, c):
            q = arm.ik(p, [qs_chain[-1]], seed=0)
            if q is None:
                ok = False
                break
            qs_chain.append(q)
        if not ok:
            continue
        qs_chain.append(qg)
        W = env.polyline_to_h(qs_chain)
        valid, tags, clear, length = arm.check_paths(W[None], box)
        if not bool(valid[0]):
            continue
        if arm.route_mode(W[None], box)[0] != mode:
            continue
        return dict(W=W, clear_ladder=c, min_clear=float(clear[0]), length=float(length[0]))
    return None


def make_scene(arm, rng, ranges=RANGES):
    """장면 하나를 만든다. 반환 (scene dict 또는 None, 거절 사유)."""
    start, goal, box = sample_raw(rng, ranges)
    qs = arm.ik(start, [arm.default_q], seed=0)
    if qs is None:
        return None, "ik_start"
    qg = arm.ik(goal, [qs], seed=0)
    if qg is None:
        return None, "ik_goal"
    line = np.linspace(qs, qg, env.H)[None]
    v_free = arm.check_paths(line, env.FAR_BOX)[0]
    if not bool(v_free[0]):
        return None, "prev_invalid"
    v, tags, _, _ = arm.check_paths(line, box)
    if bool(v[0]):
        return None, "not_blocked"
    if not bool(tags[0, env.TAGS.index("obstacle")]):
        return None, "blocked_other"
    ends = np.stack([qs, qg])
    f, _ = arm.config_flags(ends, box)
    if any(bool(f[t].any()) for t in env.TAGS):
        return None, "endpoint_invalid"
    demos = {m: make_demo(arm, m, qs, qg, start, goal, box) for m in ("over", "near")}
    ok = [m for m, d in demos.items() if d is not None]
    if not ok:
        return None, "no_demo"
    kind = "both" if len(ok) == 2 else f"{ok[0]}_only"
    return dict(start=start, goal=goal, box=np.array(box), qs=qs, qg=qg, kind=kind,
                demos={m: d for m, d in demos.items() if d is not None}), "ok"
