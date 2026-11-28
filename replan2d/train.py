"""결정적 배치 추출을 사용하는 모델 학습."""
from dataclasses import dataclass, asdict
import copy
import json
from pathlib import Path
import time
import torch
from .diffusion import cosine_schedule, noise_loss, q_sample
from .models import build_model, count_parameters


@dataclass
class TrainConfig:
    """모델 종류, 난수 시드 및 학습 설정."""
    kind: str
    seed: int
    updates: int = 5000
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    T: int = 64
    log_every: int = 50
    ckpt_every: int = 500
    ema_decay: float = 0.0  # 0이면 EMA를 쓰지 않는다. E2 본 학습은 0.999(E1 연장 파일럿 근거)


def compute_loss(kind, model, cond, z, side, sched=None, t_idx=None, eps=None):
    """모델 종류별 조건, 시범, 방향에 대한 평균 손실을 반환한다."""
    if kind == 'ddpm':
        return noise_loss(model, z, cond, t_idx, eps, sched)
    if kind == 'single':
        pred = model(cond)
    elif kind == 'twohead':
        out = model(cond)
        pred = out[torch.arange(len(side), device=side.device), side]
    else:
        raise ValueError(f'알 수 없는 모델: {kind}')
    # pred와 z는 배치별 28차원 내부 경로다.
    return (pred - z).square().mean()


@torch.no_grad()
def validation_loss(kind, model, val_set, sched, device, seed=12345):
    """전체 검증 쌍의 손실과 확산 단계별 손실을 계산한다."""
    cond, z, side = val_set.all_pairs()
    if kind == 'ddpm':
        generator = torch.Generator(device='cpu').manual_seed(seed)
        t = torch.randint(sched.T, (len(z),), generator=generator)
        eps = torch.randn(z.shape, generator=generator)
        cond, z, t, eps = (x.to(device) for x in (cond, z, t, eps))
        errors = (model(q_sample(z, t, eps, sched), t, cond) - eps).square().mean(dim=1)
        by_t = [float(errors[t == i].mean()) if (t == i).any() else None
                for i in range(sched.T)]
        return {'loss': float(errors.mean()), 'loss_by_t': by_t}
    return {'loss': float(compute_loss(kind, model, cond.to(device), z.to(device),
                                       side.to(device)))}


def _append(path, item):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(item, ensure_ascii=False) + '\n')


def train(config, train_set, out_dir, device='cpu', val_set=None):
    """설정에 따라 학습하고 체크포인트와 요약을 저장해 반환한다."""
    if config.updates <= 0 or config.log_every <= 0 or config.ckpt_every <= 0:
        raise ValueError('갱신 및 기록 간격은 양수여야 합니다')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    model = build_model(config.kind).to(device)
    generator = torch.Generator(device='cpu').manual_seed(config.seed)
    sched = cosine_schedule(config.T)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)
    ema = None
    if config.ema_decay > 0:
        # 가중치 이동 평균. 학습 난수를 쓰지 않으므로 원래 가중치의 학습 경로는 EMA 유무와 같다.
        ema = copy.deepcopy(model)
        for param in ema.parameters():
            param.requires_grad_(False)
    started = time.perf_counter()
    losses, train_loss, val_loss = [], None, None
    for update in range(1, config.updates + 1):
        cond, z, side = train_set.sample_batch(config.batch_size, generator)
        t, eps = None, None
        if config.kind == 'ddpm':
            t = torch.randint(config.T, (config.batch_size,), generator=generator).to(device)
            eps = torch.randn((config.batch_size, 28), generator=generator).to(device)
        cond, z, side = cond.to(device), z.to(device), side.to(device)
        optimizer.zero_grad()
        loss = compute_loss(config.kind, model, cond, z, side, sched, t, eps)
        loss.backward()
        optimizer.step()
        if ema is not None:
            with torch.no_grad():
                # 초기에는 감쇠를 낮춰 무작위 초기 가중치가 오래 남지 않게 한다.
                decay = min(config.ema_decay, (1 + update) / (10 + update))
                for p_ema, p_model in zip(ema.parameters(), model.parameters()):
                    p_ema.mul_(decay).add_(p_model.detach(), alpha=1 - decay)
        losses.append(float(loss.detach()))
        if update % config.log_every == 0:
            train_loss = sum(losses) / len(losses)
            _append(out / 'train_log.jsonl', {'update': update, 'loss': train_loss})
            losses = []
        if update % config.ckpt_every == 0 or update == config.updates:
            checkpoint = {'model': model.state_dict(), 'config': asdict(config), 'update': update}
            if ema is not None:
                checkpoint['ema'] = ema.state_dict()
            torch.save(checkpoint, out / f'ckpt_{update:06d}.pt')
            if val_set is not None:
                model.eval()
                metrics = validation_loss(config.kind, model, val_set, sched, device)
                model.train()
                val_loss = metrics['loss']
                if ema is not None:
                    ema_metrics = validation_loss(config.kind, ema, val_set, sched, device)
                    metrics['ema'] = ema_metrics
                _append(out / 'val_log.jsonl', {'update': update, **metrics})
    if losses:
        train_loss = sum(losses) / len(losses)
    torch.save(checkpoint, out / 'last.pt')
    torch.save(generator.get_state(), out / 'rng_state.pt')
    summary = dict(config=asdict(config), parameter_count=count_parameters(model),
                   train_seconds=time.perf_counter() - started, device=str(device),
                   torch_version=torch.__version__, train_loss=train_loss, val_loss=val_loss,
                   rng_state_path=str(out / 'rng_state.pt'))
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                      encoding='utf-8')
    return summary


def load_checkpoint(path, device='cpu', use_ema=False):
    """체크포인트를 읽어 평가 모드 모델과 저장된 사전을 반환한다. use_ema면 EMA 가중치를 쓴다."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint['config']['kind']).to(device)
    if use_ema and 'ema' not in checkpoint:
        raise KeyError(f'EMA 가중치가 없는 체크포인트입니다: {path}')
    model.load_state_dict(checkpoint['ema'] if use_ema else checkpoint['model'])
    return model.eval(), checkpoint
