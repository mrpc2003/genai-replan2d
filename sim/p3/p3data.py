"""P3 데이터 적재와 조건·경로 변환. 조건 19차원 = 시작 관절 7 + 목표 관절 7 + 장애물 5(정규화)."""
from pathlib import Path

import numpy as np
import torch

import env

MODES = ("over", "near")


class P3Set:
    def __init__(self, path, arm):
        d = np.load(Path(path), allow_pickle=False)
        self.raw = {k: d[k] for k in d.files}
        self.n = len(self.raw["qs"])
        self.arm = arm
        self.cond = torch.tensor(np.stack([cond_of(arm, qs, qg, box) for qs, qg, box in
                                           zip(self.raw["qs"], self.raw["qg"], self.raw["box"])]), dtype=torch.float32)
        demo = self.raw["demo"]  # (N,2,H,7), 없는 방식은 NaN
        z = arm.q_norm(demo[:, :, 1:-1]).reshape(self.n, 2, env.Z_DIM)
        self.has = torch.tensor(self.raw["has"])
        self.z = torch.tensor(np.nan_to_num(z), dtype=torch.float32)

    def sample_batch(self, batch, gen):
        """장면을 균등 추출하고, 그 장면에 있는 시범 중 하나를 균등 추출한다."""
        i = torch.randint(self.n, (batch,), generator=gen)
        h = self.has[i]
        r = torch.rand(batch, generator=gen)
        two = h.all(dim=1)
        j = torch.where(two, (r < 0.5).long(), torch.where(h[:, 0], 0, 1))
        return self.cond[i], self.z[i, j], j


def cond_of(arm, qs, qg, box):
    return np.concatenate([arm.q_norm(qs), arm.q_norm(qg), env.box_cond(box)]).astype(np.float32)


def z_to_paths(arm, z, qs, qg):
    """z (K,98) 정규화 내부점 → (K,H,7) 라디안 경로(양 끝은 시작·목표 고정)."""
    z = z.detach().double().cpu().numpy() if torch.is_tensor(z) else np.asarray(z, dtype=float)
    inner = arm.q_denorm(z.reshape(-1, env.H - 2, env.DOF))
    K = inner.shape[0]
    return np.concatenate([np.repeat(qs[None, None], K, 0), inner, np.repeat(qg[None, None], K, 0)], axis=1)


def z_to_paths_t(arm, z, qs, qg):
    """GPU용: z (K,98) 텐서 → (K,H,7) float64 텐서."""
    lo = torch.as_tensor(arm.lower, device=z.device, dtype=torch.float64)
    hi = torch.as_tensor(arm.upper, device=z.device, dtype=torch.float64)
    inner = (z.double().reshape(-1, env.H - 2, env.DOF) + 1) / 2 * (hi - lo) + lo
    K = inner.shape[0]
    a = torch.as_tensor(qs, device=z.device, dtype=torch.float64).expand(K, 1, env.DOF)
    b = torch.as_tensor(qg, device=z.device, dtype=torch.float64).expand(K, 1, env.DOF)
    return torch.cat([a, inner, b], dim=1)
