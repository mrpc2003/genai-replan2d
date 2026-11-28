"""모델 후보 생성과 공통 기하 판정."""
import zlib
import numpy as np
import torch
from .data import scene_condition, z_to_path
from .diffusion import sample_ddpm, sample_ddim
from .geometry import check_path, route_side, path_length


def candidate_noise(eval_seed, scene_id, repeat, candidate_id, T=64, z_dim=28):
    """장면과 후보별 독립 난수로 초기값과 단계 잡음을 반환한다."""
    rng = np.random.default_rng([eval_seed, zlib.crc32(scene_id.encode()), repeat, candidate_id])
    return (rng.standard_normal(z_dim).astype(np.float32),
            rng.standard_normal((T, z_dim)).astype(np.float32))


@torch.no_grad()
def generate_candidates(kind, model, scenes, K, *, sampler='ddpm', S=64, sched=None,
                        eval_seed=0, repeat=0, device='cpu'):
    """장면과 모델로 K개 경로를 생성해 (N,K,16,2) 배열로 반환한다."""
    if kind == 'single' and K != 1 or kind == 'twohead' and K != 2:
        raise ValueError('기준선의 후보 수가 맞지 않습니다')
    if kind not in ('ddpm', 'single', 'twohead') or K <= 0:
        raise ValueError('모델 종류 또는 후보 수가 잘못되었습니다')
    if not scenes:
        return np.empty((0, K, 16, 2), dtype=np.float64)
    cond = torch.tensor(np.stack([scene_condition(s) for s in scenes]), dtype=torch.float32,
                        device=device)
    if kind == 'ddpm':
        if sched is None or sampler not in ('ddpm', 'ddim'):
            raise ValueError('확산 스케줄 또는 샘플러가 잘못되었습니다')
        samples = [candidate_noise(eval_seed, s.scene_id, repeat, k, sched.T)
                   for s in scenes for k in range(K)]
        start = torch.tensor(np.stack([x[0] for x in samples]), device=device)
        cond = cond.repeat_interleave(K, dim=0)
        if sampler == 'ddpm':
            noise = torch.tensor(np.stack([x[1] for x in samples], axis=1), device=device)
            z = sample_ddpm(model, cond, start, noise, sched)
        else:
            z = sample_ddim(model, cond, start, sched, S)
        z = z.reshape(len(scenes), K, 28)
    else:
        z = model(cond).reshape(len(scenes), K, 28)
    values = z.cpu().numpy()
    return np.array([[z_to_path(values[i, k], scene.hand_xy, scene.goal_xy)
                      for k in range(K)]
                     for i, scene in enumerate(scenes)], dtype=np.float64)


def judge_scene(scene, cand_paths):
    """후보를 검사하고 최단 유효 후보와 판정 기록을 반환한다."""
    valid, tags, sides, lengths = [], [], [], []
    for path in cand_paths:
        check = check_path(path, scene.obstacle_after, scene.hand_xy, scene.goal_xy)
        # 형식 또는 비유한 경로는 방향과 길이를 안전하게 분류할 수 없다.
        if 'shape' in check.reasons or 'nonfinite' in check.reasons:
            side, length = 'none', None
        else:
            side, length = route_side(path, scene.obstacle_after), path_length(path)
        item_tags = list(check.reasons)
        if side in ('up', 'down') and side not in scene.feasible_sides:
            item_tags.append('blocked_side')
        if side == 'mixed':
            item_tags.append('mixed_side')
        tags.append(item_tags)
        valid.append(check.valid)
        sides.append(side)
        lengths.append(length)
    selected = None
    for i, ok in enumerate(valid):
        if ok and (selected is None or lengths[i] < lengths[selected] - 1e-12):
            selected = i
    valid_sides = sorted({side for side, ok in zip(sides, valid) if ok})
    return dict(scene_id=scene.scene_id, scene_type=scene.scene_type, K=len(valid),
                cand_valid=valid, cand_tags=tags, cand_side=sides, cand_length=lengths,
                selected=selected, success=selected is not None,
                selected_side=sides[selected] if selected is not None else None,
                selected_length=lengths[selected] if selected is not None else None,
                valid_sides=valid_sides, both_sides_covered={'up', 'down'} <= set(valid_sides),
                same_side_repeat=len(sides) >= 2 and len(set(sides)) == 1)


def _summarize_group(results):
    n = len(results)
    k = sum(r['K'] for r in results)
    tags, sides = {}, {}
    for r in results:
        for candidate_tags in r['cand_tags']:
            for tag in candidate_tags:
                tags[tag] = tags.get(tag, 0) + 1
        for side in r['cand_side']:
            sides[side] = sides.get(side, 0) + 1
    both = [r for r in results if r['scene_type'] == 'both']
    return dict(n_scenes=n, success_rate=sum(r['success'] for r in results) / n if n else None,
                candidate_valid_rate=sum(sum(r['cand_valid']) for r in results) / k if k else None,
                tag_counts=tags, cand_side_counts=sides,
                both_sides_covered_rate=(sum(r['both_sides_covered'] for r in both) / len(both)
                                         if both else None),
                same_side_repeat_rate=(sum(r['same_side_repeat'] for r in results) / n
                                       if n else None))


def summarize(results):
    """장면 결과를 전체와 장면 유형별 비율 및 개수로 집계한다."""
    types = sorted({r['scene_type'] for r in results})
    return {'overall': _summarize_group(results),
            'by_scene_type': {t: _summarize_group([r for r in results if r['scene_type'] == t])
                              for t in types}}
