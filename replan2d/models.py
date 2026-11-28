"""확산과 회귀 기준선 신경망."""
import math
import torch
from torch import nn


def sinusoidal_embedding(t_idx, dim=32, max_period=10000.0):
    """단계 인덱스를 사인·코사인 시간 임베딩으로 변환한다."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t_idx.device) / half)
    phase = t_idx[:, None] * freqs[None, :]
    return torch.cat((phase.sin(), phase.cos()), dim=1)


def _body(input_dim, hidden):
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                         nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())


class NoisePredictor(nn.Module):
    """조건과 확산 단계에서 잡음을 예측하는 MLP."""
    def __init__(self, z_dim=28, cond_dim=8, time_dim=32, hidden=256):
        """입력 차원과 은닉 크기로 잡음 예측기를 구성한다."""
        super().__init__()
        self.time_dim = time_dim
        self.net = nn.Sequential(_body(z_dim + cond_dim + time_dim, hidden),
                                 nn.Linear(hidden, z_dim))

    def forward(self, z_t, t_idx, cond):
        """잡음 경로, 단계, 조건으로 예측 잡음을 반환한다."""
        embedding = sinusoidal_embedding(t_idx, self.time_dim).to(z_t)
        return self.net(torch.cat((z_t, cond, embedding), dim=1))


class SingleMLP(nn.Module):
    """조건에서 경로 하나를 회귀하는 MLP."""
    def __init__(self, cond_dim=8, z_dim=28, hidden=256):
        """조건과 출력 차원으로 단일 경로 모델을 구성한다."""
        super().__init__()
        self.net = nn.Sequential(_body(cond_dim, hidden), nn.Linear(hidden, z_dim))

    def forward(self, cond):
        """조건에 대한 내부 경로 좌표를 반환한다."""
        return self.net(cond)


class TwoHeadMLP(nn.Module):
    """위와 아래 경로를 각각 출력하는 두 머리 MLP."""
    def __init__(self, cond_dim=8, z_dim=28, hidden=256):
        """공유 몸통과 두 경로 출력 머리를 구성한다."""
        super().__init__()
        self.body = _body(cond_dim, hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, z_dim) for _ in range(2)])

    def forward(self, cond):
        """조건에 대한 위·아래 머리 출력을 차례로 반환한다."""
        h = self.body(cond)
        return torch.stack([head(h) for head in self.heads], dim=1)


def build_model(kind):
    """종류 이름에 해당하는 초기 모델을 반환한다."""
    models = {'ddpm': NoisePredictor, 'single': SingleMLP, 'twohead': TwoHeadMLP}
    if kind not in models:
        raise ValueError(f'알 수 없는 모델: {kind}')
    return models[kind]()


def count_parameters(model):
    """모델의 전체 파라미터 수를 반환한다."""
    return sum(p.numel() for p in model.parameters())
