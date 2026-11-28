"""P3 관절 공간 모델 학습. 2D와 같은 NoisePredictor·SingleMLP 구조를 차원만 바꿔 쓴다.

사용: bash sim/isaac_python.sh sim/p3/train_p3.py --kind ddpm --data ../data/p3 --self-matrix <json> --out ../runs/p3/ddpm
체크포인트마다 val 전체로 성공률(공통 검사기)을 기록한다. 최적 지점 선택은 select_p3.py에서 한다.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

import env  # noqa: E402
import p3data  # noqa: E402
from replan2d.diffusion import cosine_schedule, noise_loss  # noqa: E402
from replan2d.models import NoisePredictor, SingleMLP, TwoHeadMLP, count_parameters  # noqa: E402
from p3eval import val_success  # noqa: E402

HIDDEN = 512


def build(kind):
    if kind == "ddpm":
        return NoisePredictor(z_dim=env.Z_DIM, cond_dim=env.COND_DIM, hidden=HIDDEN)
    if kind == "single":
        return SingleMLP(cond_dim=env.COND_DIM, z_dim=env.Z_DIM, hidden=HIDDEN)
    if kind == "twohead":
        return TwoHeadMLP(cond_dim=env.COND_DIM, z_dim=env.Z_DIM, hidden=HIDDEN)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["ddpm", "single", "twohead"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--self-matrix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=400000)
    ap.add_argument("--ckpt-every", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arm = env.Arm(a.self_matrix, device="cuda")
    tr = p3data.P3Set(Path(a.data) / "train.npz", arm)
    va = p3data.P3Set(Path(a.data) / "val.npz", arm)
    print(f"train {tr.n} val {va.n} params {count_parameters(build(a.kind))}", flush=True)
    torch.manual_seed(a.seed)
    model = build(a.kind).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched_d = cosine_schedule(64)
    gen = torch.Generator().manual_seed(a.seed)
    log = (out / "train_log.jsonl").open("w")
    t0 = time.time()
    run = 0.0
    for u in range(1, a.updates + 1):
        cond, z, j = tr.sample_batch(a.batch, gen)
        cond, z, j = cond.to(dev, non_blocking=True), z.to(dev, non_blocking=True), j.to(dev)
        if a.kind == "ddpm":
            t = torch.randint(64, (a.batch,), generator=gen).to(dev)
            eps = torch.randn(z.shape, generator=gen).to(dev)
            loss = noise_loss(model, z, cond, t, eps, sched_d)
        elif a.kind == "single":
            loss = (model(cond) - z).square().mean()
        else:  # 2D와 같이 머리 하나가 한 방식(0=over, 1=near)을 맡는다
            pred = model(cond)
            loss = (pred[torch.arange(len(j), device=dev), j] - z).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + u) / (10 + u))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        run += float(loss)
        if u % 1000 == 0:
            log.write(json.dumps(dict(update=u, loss=run / 1000, sec=round(time.time() - t0, 1))) + "\n")
            log.flush()
            run = 0.0
        if u % a.ckpt_every == 0:
            ema.eval()
            res = val_success(arm, ema, a.kind, va, sched_d, dev)
            ema.train()
            rec = dict(update=u, sec=round(time.time() - t0, 1), **res)
            (out / "val_log.jsonl").open("a").write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            torch.save(dict(kind=a.kind, hidden=HIDDEN, update=u, model=model.state_dict(), ema=ema.state_dict(),
                            args=vars(a)), out / f"ckpt_{u:06d}.pt")
    (out / "summary.json").write_text(json.dumps(dict(args=vars(a), params=count_parameters(model),
                                                      seconds=time.time() - t0, torch=torch.__version__), indent=1))


if __name__ == "__main__":
    main()
