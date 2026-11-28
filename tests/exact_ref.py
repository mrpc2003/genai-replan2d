"""구현과 따로 쓴 기준 검사기.

replan2d.geometry는 float64 slab 방법을 쓴다. 여기서는 유리수(Fraction)와
분리축 판정으로 같은 규칙을 다시 계산한다. 두 결과가 다르면 둘 중 하나가 틀린 것이다.
replan2d에서 가져오는 것은 없다.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as F

R = 0.02
TOL = 1e-7
DELTA = 0.005
R_F = F(R)
TOL_F = F(TOL)


def _finite(*vals) -> bool:
    return all(math.isfinite(float(v)) for v in vals)


def inflate_exact(obs):
    x0, y0, x1, y1 = (F(float(v)) for v in obs)
    return (x0 - R_F, y0 - R_F, x1 + R_F, y1 + R_F)


def point_in_table_exact(p) -> bool:
    if not _finite(p[0], p[1]):
        return False
    x, y = F(float(p[0])), F(float(p[1]))
    lo, hi = R_F + TOL_F, 1 - R_F - TOL_F
    return lo < x < hi and lo < y < hi


def seg_hits_rect_exact(p, q, rect, tol=TOL_F) -> bool:
    """닫힌 직사각형을 tol만큼 키운 영역과 선분이 만나는지. 분리축 3개(x, y, 선분 법선)."""
    if not _finite(p[0], p[1], q[0], q[1]):
        return True
    px, py, qx, qy = (F(float(v)) for v in (p[0], p[1], q[0], q[1]))
    x0, y0, x1, y1 = rect[0] - tol, rect[1] - tol, rect[2] + tol, rect[3] + tol
    if max(px, qx) < x0 or min(px, qx) > x1:
        return False
    if max(py, qy) < y0 or min(py, qy) > y1:
        return False
    dx, dy = qx - px, qy - py
    if dx == 0 and dy == 0:
        return True
    cross = [dx * (cy - py) - dy * (cx - px) for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    if all(c > 0 for c in cross) or all(c < 0 for c in cross):
        return False
    return True


def path_valid_exact(path, obs) -> bool:
    pts = [(float(a), float(b)) for a, b in path]
    if len(pts) < 2 or not all(_finite(a, b) for a, b in pts):
        return False
    if not all(point_in_table_exact(p) for p in pts):
        return False
    rect = inflate_exact(obs)
    return not any(seg_hits_rect_exact(pts[i], pts[i + 1], rect) for i in range(len(pts) - 1))


def side_ref(path, obs) -> str:
    """장애물 중심 수직선과 만나는 점의 y로 위·아래를 정한다."""
    cx = (float(obs[0]) + float(obs[2])) / 2.0
    cy = (float(obs[1]) + float(obs[3])) / 2.0
    ys = []
    pts = [(float(a), float(b)) for a, b in path]
    for (px, py), (qx, qy) in zip(pts[:-1], pts[1:]):
        if px == qx:
            if px == cx:
                ys += [py, qy]
            continue
        if min(px, qx) <= cx <= max(px, qx):
            t = (cx - px) / (qx - px)
            ys.append(py + t * (qy - py))
    if not ys:
        return "none"
    ups = [y > cy for y in ys]
    if all(ups):
        return "up"
    if not any(ups):
        return "down"
    return "mixed"


def polyline_length(pts) -> float:
    return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def margin_corners(obs, margin=DELTA):
    x0, y0, x1, y1 = (float(v) for v in obs)
    return [
        (x0 - R - margin, y0 - R - margin),
        (x1 + R + margin, y0 - R - margin),
        (x0 - R - margin, y1 + R + margin),
        (x1 + R + margin, y1 + R + margin),
    ]


def brute_force_shortest(hand, goal, obs, margin=DELTA):
    """모서리 네 개의 모든 순열(길이 0~4)을 시험해 가장 짧은 유효 꼭짓점 열을 찾는다."""
    s, g = tuple(map(float, hand)), tuple(map(float, goal))
    corners = [c for c in margin_corners(obs, margin) if point_in_table_exact(c)]
    best_len, best = math.inf, None
    for k in range(len(corners) + 1):
        for mid in itertools.permutations(corners, k):
            verts = [s, *mid, g]
            if path_valid_exact(verts, obs):
                length = polyline_length(verts)
                if length < best_len - 1e-12:
                    best_len, best = length, verts
    return best_len, best


def dist_point_to_polyline(p, verts) -> float:
    best = math.inf
    for a, b in zip(verts[:-1], verts[1:]):
        ax, ay, bx, by = a[0], a[1], b[0], b[1]
        dx, dy = bx - ax, by - ay
        den = dx * dx + dy * dy
        t = 0.0 if den == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / den))
        best = min(best, math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy)))
    return best
