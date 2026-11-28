"""경유점 기반 시범 생성."""
from dataclasses import dataclass, asdict
from functools import cmp_to_key
import numpy as np
from .config import R, H, DELTA, TEACHER_MARGIN_MAX, CORRIDOR_FRAC
from .geometry import check_path, route_side, path_length, min_clearance, corridor_gaps


def corner_waypoints(obs, side, margin):
    x1, y1, x2, y2 = np.asarray(obs, dtype=np.float64)
    if side not in ('up', 'down'):
        raise ValueError('지원하지 않는 방향')
    y = y2 + R + margin if side == 'up' else y1 - R - margin
    return np.array([x1 - R - margin, y]), np.array([x2 + R + margin, y])


def side_route(hand, goal, obs, side, margin):
    a, b = corner_waypoints(obs, side, margin)
    s, g = np.asarray(hand, dtype=np.float64), np.asarray(goal, dtype=np.float64)
    best, best_length = None, float('inf')
    for vertices in ([s, g], [s, a, g], [s, b, g], [s, a, b, g]):
        path = np.asarray(vertices, dtype=np.float64)
        if check_path(path, obs, n_points=None).valid and route_side(path, obs) == side:
            length = path_length(path)
            if length < best_length - 1e-12:
                best, best_length = path, length
    return best


def resample_polyline(vertices, n=H):
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2:
        raise ValueError('꼭짓점 형식 오류')
    vertices = vertices[np.r_[True, np.any(vertices[1:] != vertices[:-1], axis=1)]]
    if not 2 <= len(vertices) <= n:
        raise ValueError('꼭짓점 수 오류')
    lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
    shares = (n - len(vertices)) * lengths / lengths.sum()
    counts = np.floor(shares).astype(int)
    fractions = shares - counts
    def compare(i, j):
        difference = fractions[i] - fractions[j]
        return (i > j) - (i < j) if abs(difference) <= 1e-12 else (-1 if difference > 0 else 1)
    order = sorted(range(len(lengths)), key=cmp_to_key(compare))
    for i in order[:n - len(vertices) - int(counts.sum())]:
        counts[i] += 1
    result = [vertices[0]]
    for a, b, count in zip(vertices[:-1], vertices[1:], counts):
        result.extend(a + (b - a) * (j / (count + 1)) for j in range(1, count + 1))
        result.append(b)
    return np.asarray(result, dtype=np.float64)


def margin_range(obs, side):
    if side not in ('up', 'down'):
        raise ValueError('지원하지 않는 방향')
    gap = corridor_gaps(obs)[0 if side == 'up' else 1]
    upper = min(TEACHER_MARGIN_MAX, CORRIDOR_FRAC * gap)
    if upper < DELTA:
        raise ValueError('여유 부족')
    return DELTA, upper


@dataclass
class Demo:
    scene_id: str
    path_id: int
    route_side: str
    teacher_margin: float
    path_16: list[list[float]]
    length: float
    min_clearance: float
    generation_attempt: int

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Demo(**d)


def make_demos(scene, n_per_scene=4, max_attempts=100):
    rng = np.random.default_rng([scene.scene_seed, 1])
    result = []
    sides = [s for s in ('up', 'down') if s in scene.feasible_sides]
    for side in sides:
        count = n_per_scene // 2 if len(sides) == 2 else n_per_scene
        low, high = margin_range(scene.obstacle_after, side)
        for i in range(count):
            lo = low + (high - low) * i / count
            hi = low + (high - low) * (i + 1) / count
            for attempt in range(1, max_attempts + 1):
                margin = float(rng.uniform(lo, hi))
                vertices = side_route(scene.hand_xy, scene.goal_xy, scene.obstacle_after, side, margin)
                if vertices is None:
                    continue
                path = resample_polyline(vertices)
                if check_path(path, scene.obstacle_after, scene.hand_xy, scene.goal_xy).valid:
                    result.append(Demo(scene.scene_id, len(result), side, margin, path.tolist(), path_length(path), min_clearance(path, scene.obstacle_after), attempt))
                    break
            else:
                raise RuntimeError('시범 생성 실패')
    return result
