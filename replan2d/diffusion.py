"""조건부 확산의 순방향 및 역방향 계산."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class Schedule:
    """float64 확산 상수와 단계 수를 보관한다."""
    T: int
    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bars: torch.Tensor


def cosine_schedule(T=64, s=0.008, max_beta=0.999):
    """코사인 누적 스케줄을 T단계 float64 상수로 반환한다."""
    u = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((u / T + s) / (1 + s)) * math.pi / 2).square()
    betas = (1 - f[1:] / f[:-1]).clamp(max=max_beta)
    alphas = 1 - betas
    return Schedule(T, betas, alphas, torch.cumprod(alphas, 0))


def _extract(values, index, x):
    return values.to(device=x.device, dtype=x.dtype)[index].reshape(-1, 1)


def q_sample(z0, t_idx, eps, sched):
    """깨끗한 z0와 잡음 eps로 선택 단계의 z_t를 반환한다."""
    # a는 배치별 누적 alpha, z0와 eps는 (B, 28)이다.
    a = _extract(sched.alpha_bars, t_idx, z0)
    return a.sqrt() * z0 + (1 - a).sqrt() * eps


def predict_z0(z_t, t_idx, eps_hat, sched):
    """단계별 z_t와 예측 잡음으로 깨끗한 경로를 추정한다."""
    a = _extract(sched.alpha_bars, t_idx, z_t)
    return (z_t - (1 - a).sqrt() * eps_hat) / a.sqrt()


def noise_loss(model, z0, cond, t_idx, eps, sched):
    """조건과 노이즈 표본에 대한 평균 제곱 예측 손실을 반환한다."""
    return (eps - model(q_sample(z0, t_idx, eps, sched), t_idx, cond)).square().mean()


def ddpm_step(z_t, t_idx, eps_hat, noise, sched):
    """한 역확산 단계에서 고정 사후 분산으로 이전 표본을 반환한다."""
    beta = sched.betas[t_idx].to(z_t)
    alpha = sched.alphas[t_idx].to(z_t)
    bar = sched.alpha_bars[t_idx].to(z_t)
    # z_t, eps_hat, noise는 모두 (B, 28), 스케줄 항은 스칼라다.
    mean = (z_t - beta / (1 - bar).sqrt() * eps_hat) / alpha.sqrt()
    if t_idx == 0:
        return mean
    prev = sched.alpha_bars[t_idx - 1].to(z_t)
    return mean + (beta * (1 - prev) / (1 - bar)).sqrt() * noise


def ddim_timesteps(T, S):
    """T를 S로 균등 분할한 내림차순 단계 인덱스를 반환한다."""
    if S <= 0 or T <= 0 or T % S:
        raise ValueError('T는 양수 S로 나누어떨어져야 합니다')
    stride = T // S
    return list(range(stride * (S - 1), -1, -stride))


def ddim_step(z_t, t_idx, prev_idx, eps_hat, sched):
    """결정적 DDIM 한 단계로 이전 표본을 반환한다."""
    indices = torch.full((len(z_t),), t_idx, dtype=torch.long, device=z_t.device)
    clean = predict_z0(z_t, indices, eps_hat, sched)
    if prev_idx == -1:
        return clean
    bar = sched.alpha_bars[prev_idx].to(z_t)
    return bar.sqrt() * clean + (1 - bar).sqrt() * eps_hat


def _record(traj, t, z, pred):
    traj.append(dict(t_idx=t, z_t=z.detach().cpu().clone(), z0_hat=pred.detach().cpu().clone()))


@torch.no_grad()
def sample_ddpm(model, cond, z_start, step_noise, sched, start_idx=None,
                return_trajectory=False):
    """지정 시작점부터 DDPM 역확산하고 선택적으로 중간 추정을 반환한다."""
    z = z_start
    traj = []
    for t in range(sched.T - 1 if start_idx is None else start_idx, -1, -1):
        idx = torch.full((len(z),), t, device=z.device, dtype=torch.long)
        eps = model(z, idx, cond)
        if return_trajectory:
            _record(traj, t, z, predict_z0(z, idx, eps, sched))
        z = ddpm_step(z, t, eps, step_noise[t], sched)
    return (z, traj) if return_trajectory else z


@torch.no_grad()
def sample_ddim(model, cond, z_start, sched, S, return_trajectory=False):
    """S단계 결정적 DDIM을 수행하고 선택적으로 중간 추정을 반환한다."""
    steps = ddim_timesteps(sched.T, S)
    z, traj = z_start, []
    for i, t in enumerate(steps):
        idx = torch.full((len(z),), t, device=z.device, dtype=torch.long)
        eps = model(z, idx, cond)
        if return_trajectory:
            _record(traj, t, z, predict_z0(z, idx, eps, sched))
        z = ddim_step(z, t, steps[i + 1] if i + 1 < len(steps) else -1, eps, sched)
    return (z, traj) if return_trajectory else z
