"""공통 기하 검사."""
from dataclasses import dataclass
import numpy as np
from .config import R, TOL, H, ENDPOINT_EPS


def inflate(obs):
    return np.asarray(obs, dtype=np.float64) + np.array([-R, -R, R, R])


def point_in_table(p):
    p = np.asarray(p, dtype=np.float64)
    return bool(np.all(np.isfinite(p)) and np.all(p > R + TOL) and np.all(p < 1 - R - TOL))


def segment_hits_rect(p, q, rect, tol=TOL):
    p, q, rect = (np.asarray(x, dtype=np.float64) for x in (p, q, rect))
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)):
        return True
    lo, hi = rect[:2] - tol, rect[2:] + tol
    direction = q - p
    t0, t1 = 0.0, 1.0
    for i in range(2):
        if direction[i] == 0:
            if p[i] < lo[i] or p[i] > hi[i]:
                return False
        else:
            a, b = (lo[i] - p[i]) / direction[i], (hi[i] - p[i]) / direction[i]
            t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
            if t0 > t1:
                return False
    return True


@dataclass(frozen=True)
class PathCheck:
    valid: bool
    reasons: tuple[str, ...]
    first_bad_segment: int | None
    bad_points: tuple[int, ...]


def check_path(path, obs, start=None, goal=None, n_points=H):
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 2 or (path.shape[0] != n_points if n_points is not None else path.shape[0] < 2):
        return PathCheck(False, ('shape',), None, ())
    if not np.all(np.isfinite(path)):
        return PathCheck(False, ('nonfinite',), None, ())
    reasons = []
    if ((start is not None and np.max(np.abs(path[0] - np.asarray(start, dtype=np.float64))) > ENDPOINT_EPS)
            or (goal is not None and np.max(np.abs(path[-1] - np.asarray(goal, dtype=np.float64))) > ENDPOINT_EPS)):
        reasons.append('endpoint')
    bad = tuple(i for i, p in enumerate(path) if not point_in_table(p))
    if bad:
        reasons.append('table')
    rect = inflate(obs)
    first = next ( (i for i in range(len(path) - 1) if segment_hits_rect(path[i], path[i + 1], rect)), None )
    if first is not None:
        reasons.append('obstacle')
    return PathCheck(not reasons, tuple(reasons), first, bad)


def path_valid(path, obs, start=None, goal=None, n_points=H):
    return check_path(path, obs, start, goal, n_points).valid


def path_length(path):
    return float(np.linalg.norm(np.diff(np.asarray(path, dtype=np.float64), axis=0), axis=1).sum())


def segment_rect_distance(p, q, rect):
    p, q, rect = (np.asarray(x, dtype=np.float64) for x in (p, q, rect))
    if segment_hits_rect(p, q, rect, tol=0.0):
        return 0.0
    lo, hi = rect[:2], rect[2:]
    def point_rect(x):
        return np.linalg.norm(np.maximum(np.maximum(lo - x, x - hi), 0.0))
    d = q - p
    denom = np.dot(d, d)
    distances = [point_rect(p), point_rect(q)]
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            corner = np.array([x, y])
            t = np.clip(np.dot(corner - p, d) / denom, 0, 1) if denom else 0.0
            distances.append(np.linalg.norm(corner - (p + t * d)))
    return float(min(distances))


def min_clearance(path, obs):
    path = np.asarray(path, dtype=np.float64)
    table = np.min(np.concatenate((path - R, 1 - R - path), axis=1))
    rect = inflate(obs)
    return float(min(table, *(segment_rect_distance(p, q, rect) for p, q in zip(path[:-1], path[1:]))))


def corridor_gaps(obs):
    obs = np.asarray(obs, dtype=np.float64)
    return (float(1 - R - (obs[3] + R)), float(obs[1] - 2 * R))


def route_side(path, obs):
    path = np.asarray(path, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    cx, cy = (obs[0] + obs[2]) / 2, (obs[1] + obs[3]) / 2
    sides = set()
    for p, q in zip(path[:-1], path[1:]):
        if p[0] == q[0] == cx:
            ys = (p[1], q[1])
        elif p[0] != q[0] and min(p[0], q[0]) <= cx <= max(p[0], q[0]):
            ys = (p[1] + (q[1] - p[1]) * ((cx - p[0]) / (q[0] - p[0])),)
        else:
            continue
        sides.update('up' if y > cy else 'down' for y in ys)
    return 'mixed' if len(sides) == 2 else next(iter(sides), 'none')
