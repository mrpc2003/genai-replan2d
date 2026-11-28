"""E2 학습에 더한 가중치 이동 평균(EMA) 검사.

1) EMA는 학습 난수를 쓰지 않으므로 원래 가중치의 학습 경로가 EMA 유무와 같아야 한다.
2) 저장된 EMA 가중치가 매 업데이트의 원래 가중치를 손으로 평균한 값과 같아야 한다.
3) load_checkpoint(use_ema=True)가 EMA 가중치를 읽고, EMA가 없는 체크포인트면 오류를 낸다.
"""
import json

import pytest
import torch

from replan2d.data import DemoSet, build_split
from replan2d.models import build_model
from replan2d.train import TrainConfig, compute_loss, load_checkpoint, train
from replan2d.diffusion import cosine_schedule


@pytest.fixture(scope='module')
def tiny():
    scenes, demos = build_split('pilot')[:2]
    return DemoSet(scenes, demos).subset(range(6))


@pytest.mark.parametrize('kind', ['ddpm', 'twohead'])
def test_ema_does_not_change_raw_training(kind, tiny, tmp_path):
    torch.set_num_threads(1)
    plain = TrainConfig(kind, 29, updates=40, batch_size=8, ckpt_every=20)
    with_ema = TrainConfig(kind, 29, updates=40, batch_size=8, ckpt_every=20, ema_decay=0.999)
    train(plain, tiny, tmp_path / 'plain', val_set=tiny)
    train(with_ema, tiny, tmp_path / 'ema', val_set=tiny)
    a, _ = load_checkpoint(tmp_path / 'plain' / 'last.pt')
    b, cb = load_checkpoint(tmp_path / 'ema' / 'last.pt')
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    assert 'ema' in cb
    log = [json.loads(x) for x in (tmp_path / 'ema' / 'val_log.jsonl').read_text().splitlines()]
    assert [r['update'] for r in log] == [20, 40] and all('ema' in r for r in log)
    with pytest.raises(KeyError):
        load_checkpoint(tmp_path / 'plain' / 'last.pt', use_ema=True)


def test_ema_matches_manual_average(tiny, tmp_path):
    """train.py와 독립적으로 같은 난수 순서의 학습을 돌리며 EMA를 손으로 계산해 대조한다."""
    torch.set_num_threads(1)
    kind, seed, updates, batch, decay = 'ddpm', 47, 30, 8, 0.9
    cfg = TrainConfig(kind, seed, updates=updates, batch_size=batch, ckpt_every=updates, ema_decay=decay)
    train(cfg, tiny, tmp_path / 'run')
    ema_model, _ = load_checkpoint(tmp_path / 'run' / 'last.pt', use_ema=True)

    torch.manual_seed(seed)
    model = build_model(kind)
    gen = torch.Generator(device='cpu').manual_seed(seed)
    sched = cosine_schedule(64)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    avg = [p.detach().clone().double() for p in model.parameters()]
    for u in range(1, updates + 1):
        cond, z, side = tiny.sample_batch(batch, gen)
        t = torch.randint(64, (batch,), generator=gen)
        eps = torch.randn((batch, 28), generator=gen)
        opt.zero_grad()
        compute_loss(kind, model, cond, z, side, sched, t, eps).backward()
        opt.step()
        d = min(decay, (1 + u) / (10 + u))
        avg = [d * a + (1 - d) * p.detach().double() for a, p in zip(avg, model.parameters())]
    for a, p in zip(avg, ema_model.parameters()):
        assert torch.allclose(a.float(), p, atol=1e-6)
