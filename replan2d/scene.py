"""재현 가능한 장면 생성."""
from dataclasses import dataclass, asdict
import numpy as np
from .config import *
from .geometry import corridor_gaps, path_valid, point_in_table, inflate, segment_hits_rect


@dataclass
class Scene:
    scene_id: str
    parent_scene_id: str
    split: str
    scene_type: str
    scene_seed: int
    hand_xy: list[float]
    goal_xy: list[float]
    obstacle_before: list[float]
    obstacle_after: list[float]
    nominal_path: list[list[float]]
    feasible_sides: list[str]
    min_corridor_gap: float
    width_regime: str
    nominal_blocked: bool
    generation_attempt: int

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Scene(**d)


def straight_path(a, b, n=H):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    path = a + np.linspace(0, 1, n, dtype=np.float64)[:, None] * (b - a)
    path[0], path[-1] = a, b
    return path


def feasible_sides(obs):
    return [s for s, gap in zip(('up', 'down'), corridor_gaps(obs)) if gap >= MIN_GAP - TOL]


def make_scene(hand, goal, obs_after, *, scene_id, split, scene_type, scene_seed=0, parent_scene_id=None, width_regime='id', generation_attempt=1):
    hand, goal, obs = (np.asarray(x, dtype=np.float64) for x in (hand, goal, obs_after))
    before = obs + np.array([0, PARK_DY, 0, PARK_DY])
    path = straight_path(hand, goal)
    sides = feasible_sides(obs)
    gaps = dict(zip(('up', 'down'), corridor_gaps(obs)))
    gap = min(gaps[s] for s in sides) if sides else max(gaps.values())
    return Scene(scene_id, scene_id if parent_scene_id is None else parent_scene_id, split, scene_type, int(scene_seed), hand.tolist(), goal.tolist(), before.tolist(), obs.tolist(), path.tolist(), sides, float(gap), width_regime, not path_valid(path, obs, hand, goal), generation_attempt)


def sample_raw(rng, scene_type, width_regime):
    if scene_type not in ('both', 'up_only'):
        raise ValueError('지원하지 않는 장면 유형')
    if width_regime not in ('id', 'ood'):
        raise ValueError('지원하지 않는 폭 범위')
    hand = np.array([rng.uniform(*HAND_X), rng.uniform(*HAND_GOAL_Y)])
    goal = np.array([rng.uniform(*GOAL_X), rng.uniform(*HAND_GOAL_Y)])
    cx = rng.uniform(*OBS_CX)
    width = rng.uniform(*(OBS_W_ID if width_regime == 'id' else OBS_W_OOD))
    height = rng.uniform(*(BOTH_H if scene_type == 'both' else ONE_SIDE_H))
    ymin = rng.uniform(2 * R + MIN_GAP, 1 - 2 * R - MIN_GAP - height) if scene_type == 'both' else 0.0
    return hand, goal, np.array([cx - width / 2, ymin, cx + width / 2, ymin + height])


def is_accepted(hand, goal, obs, scene_type):
    if scene_type not in ('both', 'up_only'):
        return False
    rect = inflate(obs)
    return bool(point_in_table(hand) and point_in_table(goal) and not segment_hits_rect(hand, hand, rect) and not segment_hits_rect(goal, goal, rect) and not path_valid(straight_path(hand, goal), obs, hand, goal) and feasible_sides(obs) == (['up', 'down'] if scene_type == 'both' else ['up']))


def generate_scene(scene_seed, scene_type, width_regime, *, scene_id, split, parent_scene_id=None, max_attempts=10000):
    if scene_type not in ('both', 'up_only'):
        raise ValueError('지원하지 않는 장면 유형')
    rng = np.random.default_rng(scene_seed)
    for attempt in range(1, max_attempts + 1):
        hand, goal, obs = sample_raw(rng, scene_type, width_regime)
        if is_accepted(hand, goal, obs, scene_type):
            return make_scene(hand, goal, obs, scene_id=scene_id, split=split, scene_type=scene_type, scene_seed=scene_seed, parent_scene_id=parent_scene_id, width_regime=width_regime, generation_attempt=attempt)
    raise RuntimeError('장면 생성 실패')


def mirror_scene(scene, *, scene_id, scene_type='down_only'):
    hand, goal = np.asarray(scene.hand_xy).copy(), np.asarray(scene.goal_xy).copy()
    hand[1], goal[1] = 1 - hand[1], 1 - goal[1]
    x1, y1, x2, y2 = scene.obstacle_after
    return make_scene(hand, goal, [x1, 1 - y2, x2, 1 - y1], scene_id=scene_id, split=scene.split, scene_type=scene_type, scene_seed=scene.scene_seed, parent_scene_id=scene.parent_scene_id, width_regime=scene.width_regime, generation_attempt=scene.generation_attempt)
