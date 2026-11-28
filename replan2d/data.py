"""분할 생성과 장면 단위 학습 데이터."""
from pathlib import Path
import numpy as np
import torch
from .scene import Scene, generate_scene, mirror_scene
from .demos import Demo, make_demos
from .io import read_jsonl

SPLIT_SPECS = {
    'pilot': dict(n_both=100, n_pair=50, regime='id', seed_base=1_000_000),
    'pilot_val': dict(n_both=50, n_pair=25, regime='id', seed_base=2_000_000),
    'train': dict(n_both=1000, n_pair=500, regime='id', seed_base=3_000_000),
    'val': dict(n_both=150, n_pair=75, regime='id', seed_base=4_000_000),
    'id_test': dict(n_both=150, n_pair=75, regime='id', seed_base=5_000_000),
    'ood_test': dict(n_both=150, n_pair=75, regime='ood', seed_base=6_000_000),
}
PAIR_SEED_OFFSET = 500_000


def _range(values):
    return dict(min=float(np.min(values)), median=float(np.median(values)),
                max=float(np.max(values)))


def build_split(name):
    """분할 이름으로 장면, 시범 및 생성 통계를 반환한다."""
    spec = SPLIT_SPECS[name]
    scenes = []
    for i in range(spec['n_both']):
        scenes.append(generate_scene(spec['seed_base'] + i, 'both', spec['regime'],
                                     scene_id=f'{name}-both-{i:04d}', split=name))
    for j in range(spec['n_pair']):
        up = generate_scene(spec['seed_base'] + PAIR_SEED_OFFSET + j, 'up_only',
                            spec['regime'], scene_id=f'{name}-up-{j:04d}', split=name,
                            parent_scene_id=f'{name}-pair-{j:04d}')
        scenes.extend((up, mirror_scene(up, scene_id=f'{name}-down-{j:04d}')))
    demos = [demo for scene in scenes for demo in make_demos(scene)]
    types = {}
    for kind in ('both', 'up_only', 'down_only'):
        group = [s for s in scenes if s.scene_type == kind]
        attempts = [s.generation_attempt for s in group]
        types[kind] = dict(count=len(group), generation_attempt_sum=sum(attempts),
                           generation_attempt_mean=float(np.mean(attempts)),
                           generation_attempt_max=max(attempts))
    stats = dict(scene_types=types, min_corridor_gap=_range([s.min_corridor_gap for s in scenes]),
                 demo_generation_attempt_sum=sum(d.generation_attempt for d in demos),
                 demo_length_by_side={side: _range([d.length for d in demos
                                                    if d.route_side == side])
                                      for side in ('up', 'down')})
    return scenes, demos, stats


def norm(x):
    """좌표 x를 [-1, 1] 기준으로 정규화해 반환한다."""
    return 2 * np.asarray(x, dtype=np.float64) - 1


def denorm(z):
    """정규화 좌표 z를 원래 좌표로 변환해 반환한다."""
    return (np.asarray(z, dtype=np.float64) + 1) / 2


def scene_condition(scene):
    """장면의 손, 목표, 교란 후 장애물 조건 벡터를 반환한다."""
    return norm(scene.hand_xy + scene.goal_xy + scene.obstacle_after)


def path_to_z(path16):
    """16점 경로의 내부 14점을 정규화한 28차원 벡터를 반환한다."""
    return norm(np.asarray(path16, dtype=np.float64)[1:-1]).reshape(28)


def z_to_path(z, hand, goal):
    """내부 벡터와 원래 시작·목표로 16점 경로를 복원한다."""
    return np.vstack((np.asarray(hand, dtype=np.float64), denorm(z).reshape(14, 2),
                      np.asarray(goal, dtype=np.float64)))


class DemoSet:
    """장면별 조건과 시범을 CPU 텐서로 보관한다."""
    def __init__(self, scenes, demos):
        """장면과 시범 목록을 장면 단위 텐서로 변환한다."""
        self.scenes = list(scenes)
        groups = {s.scene_id: [] for s in self.scenes}
        for demo in demos:
            if demo.scene_id in groups:
                groups[demo.scene_id].append(demo)
        self.demos_by_scene = [groups[s.scene_id] for s in self.scenes]
        counts = {len(group) for group in self.demos_by_scene}
        if len(counts) != 1 or not counts or 0 in counts:
            raise ValueError('장면당 시범 수가 일정하고 양수여야 합니다')
        self.cond = torch.tensor(np.stack([scene_condition(s) for s in self.scenes]),
                                 dtype=torch.float32)
        self.z = torch.tensor(np.array([[path_to_z(d.path_16) for d in group]
                                        for group in self.demos_by_scene]), dtype=torch.float32)
        self.side = torch.tensor([[{'up': 0, 'down': 1}[d.route_side] for d in group]
                                  for group in self.demos_by_scene], dtype=torch.int64)

    def subset(self, scene_indices):
        """장면 인덱스에 해당하는 새 데이터셋을 반환한다."""
        indices = list(scene_indices)
        return DemoSet([self.scenes[i] for i in indices],
                       [d for i in indices for d in self.demos_by_scene[i]])

    def sample_batch(self, batch_size, generator):
        """CPU 생성기로 장면과 시범을 각각 균등 복원 추출한다."""
        i = torch.randint(len(self.scenes), (batch_size,), generator=generator)
        j = torch.randint(self.z.shape[1], (batch_size,), generator=generator)
        return self.cond[i], self.z[i, j], self.side[i, j]

    def all_pairs(self):
        """모든 장면과 시범 쌍을 CPU 텐서로 반환한다."""
        n, d, _ = self.z.shape
        return self.cond.repeat_interleave(d, 0), self.z.reshape(n * d, 28), self.side.reshape(-1)


def load_split(dir_path):
    """분할 디렉터리의 JSONL을 장면과 시범 목록으로 읽는다."""
    path = Path(dir_path)
    return ([Scene.from_dict(x) for x in read_jsonl(path / 'scenes.jsonl')],
            [Demo.from_dict(x) for x in read_jsonl(path / 'demos.jsonl')])
