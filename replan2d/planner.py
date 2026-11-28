"""가시성 그래프 계획기."""
from dataclasses import dataclass
import heapq
import numpy as np
from .config import R, DELTA
from .geometry import point_in_table, check_path, path_length, route_side
from .demos import resample_polyline


@dataclass
class PlanResult:
    success: bool
    path_16: np.ndarray | None
    vertices: np.ndarray | None
    length: float
    side: str


def plan_geometric(hand, goal, obs, margin=DELTA):
    x1, y1, x2, y2 = np.asarray(obs, dtype=np.float64)
    nodes = [np.asarray(hand, dtype=np.float64), np.asarray(goal, dtype=np.float64)]
    nodes += [np.array(p, dtype=np.float64) for p in ((x1-R-margin, y1-R-margin), (x2+R+margin, y1-R-margin), (x1-R-margin, y2+R+margin), (x2+R+margin, y2+R+margin))]
    active = [0, 1] + [i for i in range(2, 6) if point_in_table(nodes[i])]
    distances = [float('inf')] * 6
    previous = [None] * 6
    distances[0] = 0.0
    queue = [(0.0, 0)]
    visited = set()
    while queue:
        distance, u = heapq.heappop(queue)
        if u in visited:
            continue
        visited.add(u)
        if u == 1:
            break
        for v in active:
            if v == u or v in visited or not check_path([nodes[u], nodes[v]], obs, n_points=None).valid:
                continue
            candidate = distance + float(np.linalg.norm(nodes[v] - nodes[u]))
            if candidate < distances[v] or (candidate == distances[v] and (previous[v] is None or u < previous[v])):
                distances[v], previous[v] = candidate, u
                heapq.heappush(queue, (candidate, v))
    failure = PlanResult(False, None, None, float('inf'), 'none')
    if 1 not in visited:
        return failure
    order, node = [], 1
    while node is not None:
        order.append(node)
        node = previous[node]
    vertices = np.asarray([nodes[i] for i in reversed(order)])
    path = resample_polyline(vertices)
    if not check_path(path, obs, hand, goal).valid:
        return failure
    return PlanResult(True, path, vertices, path_length(path), route_side(path, obs))
