"""E1 연장 파일럿: 업데이트 수, 가중치 이동 평균(EMA), 학습률 감쇠가 생성 정밀도에 주는 영향.

파일럿(20,000회)에서 DDPM 손실이 아직 내려가는 중이었고, 후보가 장애물 모서리를 스치는
실패가 대부분이었다. 본 학습의 업데이트 수와 설정 변경 여부를 정할 근거를 만들기 위해
- 계획서 표 3의 설정(학습률 고정)으로 더 길게 학습하면서 원래 가중치와 EMA 가중치를 함께 평가하고
- 학습률 코사인 감쇠를 쓴 실행을 따로 돌린다.
진단용이다. replan2d/train.py는 바꾸지 않고, 학습 반복문은 train.py와 같은 난수 순서를 쓴다
(학습률 고정·원래 가중치의 20,000회 결과가 파일럿과 같아야 한다).

사용법(서버, GPU 두 장에 나눠 실행한 뒤 보고서 생성):
    python scripts/e1_extend.py --data ../data --out results/e1 --device cuda:0 --schedules constant
    python scripts/e1_extend.py --data ../data --out results/e1 --device cuda:1 --schedules cosine
    python scripts/e1_extend.py --out results/e1 --report
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from exp_common import (env_info, evaluate_config, git_rev, loss_by_t, planner_lengths,  # noqa: E402
                        restore_test)
from replan2d.config import R  # noqa: E402
from replan2d.data import DemoSet, load_split  # noqa: E402
from replan2d.diffusion import cosine_schedule  # noqa: E402
from replan2d.geometry import inflate, segment_hits_rect, segment_rect_distance  # noqa: E402
from replan2d.models import build_model  # noqa: E402
from replan2d.train import compute_loss, validation_loss  # noqa: E402

DEFAULT_K = {"ddpm": 2, "single": 1, "twohead": 2}
OVERFIT_IDX = [0, 1, 2, 3, 100, 101, 102, 103]
SEED, LR, WD, BATCH, T = 11, 3e-4, 1e-4, 256, 64     # 계획서 표 3과 파일럿 설정
T_SHOW = (1, 2, 4, 8, 16, 32, 64)


def signed_margin(path, obs):
    """경로와 팽창 장애물 사이의 부호 있는 여유(작업 영역 단위).

    양수면 팽창 장애물에서 떨어진 거리, 음수면 팽창 영역을 파고든 깊이다.
    -R(= -0.02)보다 작으면 실제 장애물 안쪽까지 들어간 것이다.
    """
    path, obs = np.asarray(path, dtype=np.float64), np.asarray(obs, dtype=np.float64)
    segs = list(zip(path[:-1], path[1:]))

    def hits(r):
        rect = np.array([obs[0] - r, obs[1] - r, obs[2] + r, obs[3] + r])
        return any(segment_hits_rect(p, q, rect, tol=0.0) for p, q in segs)

    if not hits(R):
        rect = inflate(obs)
        return float(min(segment_rect_distance(p, q, rect) for p, q in segs))
    lo = -min(obs[2] - obs[0], obs[3] - obs[1]) / 2 + 1e-9      # 장애물이 선으로 줄어드는 한계
    if hits(lo):
        return float(lo - R)
    hi = R
    for _ in range(16):                                           # 이분법: 닿지 않는 최대 팽창량
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if hits(mid) else (mid, hi)
    return float(lo - R)


def margin_bins(scenes, paths):
    """후보를 장애물 여유에 따라 나눈 비율: 통과, 얕게 스침, 팽창 영역 침범, 실제 장애물 관통."""
    vals = [signed_margin(p, s.obstacle_after) for s, cand in zip(scenes, paths) for p in cand
            if np.all(np.isfinite(p))]
    v = np.array(vals)
    return {"n": len(v), "clear": float(np.mean(v >= 0)),
            "graze_lt_0.005": float(np.mean((v < 0) & (v >= -0.005))),
            "inflated_zone": float(np.mean((v < -0.005) & (v >= -R))),
            "inside_obstacle": float(np.mean(v < -R)), "median": float(np.median(v))}


def eval_point(kind, model, sched, device, val_set, train_set, plen_val, plen_train, overfit):
    """한 체크포인트를 평가한다. overfit이면 학습 장면에서만 생성하고 복원 시험을 더한다."""
    reps = (5 if overfit else 3) if kind == "ddpm" else 1
    row = {}
    if kind == "ddpm":
        lb = loss_by_t(model, val_set, sched, device, draws=2)
        row["loss_t"] = {t: lb[t - 1] for t in T_SHOW}
    row["val_loss"] = validation_loss(kind, model, val_set, sched, device)["loss"]
    ks = ((4,) if overfit else (2, 4)) if kind == "ddpm" else (DEFAULT_K[kind],)
    for K in ks:
        ev, (paths, _) = evaluate_config(kind, model, val_set.scenes, K, sampler="ddpm", S=64,
                                         sched=sched, repeats=reps, device=device,
                                         planner_len=plen_val, return_last=True)
        ev["margin"] = margin_bins(val_set.scenes, paths)
        row[f"val_K{K}"] = ev
    if overfit:
        row["restore"] = restore_test(model, sched, val_set, (1, 8, 32, 64), 5, device)
    else:
        row["train_K"] = evaluate_config(kind, model, train_set.scenes, DEFAULT_K[kind], sampler="ddpm",
                                         S=64, sched=sched, repeats=1, device=device,
                                         planner_len=plen_train)
    return row


def run(kind, schedule, updates, eval_every, ema_decay, train_set, val_set, sched, device, overfit):
    """한 모델을 학습하면서 eval_every마다 원래 가중치와 EMA 가중치를 평가한다."""
    plen_val = planner_lengths(val_set.scenes)
    plen_train = planner_lengths(train_set.scenes)
    torch.manual_seed(SEED)
    model = build_model(kind).to(device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    rows, losses, started = [], [], time.perf_counter()
    for u in range(1, updates + 1):
        if schedule == "cosine":                       # 학습률을 LR에서 0까지 코사인으로 줄인다
            for g in opt.param_groups:
                g["lr"] = LR * 0.5 * (1 + math.cos(math.pi * (u - 1) / updates))
        cond, z, side = train_set.sample_batch(BATCH, gen)
        t = eps = None
        if kind == "ddpm":
            t = torch.randint(T, (BATCH,), generator=gen).to(device)
            eps = torch.randn((BATCH, 28), generator=gen).to(device)
        cond, z, side = cond.to(device), z.to(device), side.to(device)
        opt.zero_grad()
        loss = compute_loss(kind, model, cond, z, side, sched, t, eps)
        loss.backward()
        opt.step()
        with torch.no_grad():                          # EMA: 최근 약 1/(1-decay)회 가중치의 평균
            d = min(ema_decay, (1 + u) / (10 + u))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        losses.append(float(loss.detach()))
        if u % eval_every == 0:
            row = {"update": u, "train_loss": float(np.mean(losses[-1000:])),
                   "train_seconds": round(time.perf_counter() - started, 1)}
            for name, m in (("raw", model), ("ema", ema)):
                row[name] = eval_point(kind, m.eval(), sched, device, val_set, train_set,
                                       plen_val, plen_train, overfit)
            model.train()
            rows.append(row)
            K = 4 if overfit else DEFAULT_K[kind]
            print(f"[{'overfit' if overfit else 'pilot'}] {kind} {schedule} @{u}: loss {row['train_loss']:.5f} | "
                  + " | ".join(f"{n} success {row[n][f'val_K{K}']['success_rate']:.3f} "
                               f"valid {row[n][f'val_K{K}']['candidate_valid_rate']:.3f}"
                               for n in ("raw", "ema")), flush=True)
    return rows


def main_train(args):
    """선택한 학습률 방식으로 파일럿 3모델과 8장면 과적합 DDPM을 길게 학습한다."""
    sched = cosine_schedule(T)
    pilot = DemoSet(*load_split(Path(args.data) / "pilot"))
    val = DemoSet(*load_split(Path(args.data) / "pilot_val"))
    sub = pilot.subset(OVERFIT_IDX)
    for schedule in args.schedules:
        report = {"schedule": schedule, "updates": args.updates, "eval_every": args.eval_every,
                  "overfit_updates": args.overfit_updates, "ema_decay": args.ema, "seed": SEED,
                  "lr": LR, "weight_decay": WD, "batch": BATCH, "code_rev": git_rev(),
                  "env": env_info(args.device), "pilot": {}, "overfit": {}}
        started = time.perf_counter()
        report["overfit"]["ddpm"] = run("ddpm", schedule, args.overfit_updates, args.overfit_updates // 10,
                                        args.ema, sub, sub, sched, args.device, True)
        for kind in args.kinds:
            report["pilot"][kind] = run(kind, schedule, args.updates, args.eval_every, args.ema,
                                        pilot, val, sched, args.device, False)
        report["seconds"] = round(time.perf_counter() - started, 1)
        path = Path(args.out) / f"extend_{schedule}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[extend] {schedule} done in {report['seconds']} s -> {path}", flush=True)


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def main_report(args):
    """extend_*.json을 모아 그림과 표를 만든다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    reps = {p.stem.split("_", 1)[1]: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(out.glob("extend_*.json"))}
    style = {("constant", "raw"): ("tab:blue", "-"), ("constant", "ema"): ("tab:blue", "--"),
             ("cosine", "raw"): ("tab:red", "-"), ("cosine", "ema"): ("tab:red", "--")}
    label = {("constant", "raw"): "constant lr", ("constant", "ema"): "constant lr + EMA",
             ("cosine", "raw"): "cosine lr decay", ("cosine", "ema"): "cosine lr decay + EMA"}
    names = {"ddpm": "DDPM 64 steps (K=2)", "single": "single MLP (K=1)", "twohead": "two-head MLP (K=2)"}
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
    for col, kind in enumerate(("ddpm", "single", "twohead")):
        ax = axes[0, col]
        for (sch, w), (color, ls) in style.items():
            rows = reps.get(sch, {}).get("pilot", {}).get(kind)
            if rows:
                key = f"val_K{DEFAULT_K[kind]}"
                ax.plot([r["update"] for r in rows], [r[w][key]["success_rate"] for r in rows],
                        color=color, linestyle=ls, marker="o", markersize=3, label=label[(sch, w)])
        ax.set_title(f"{names[kind]}: pilot_val scene success")
        ax.set_ylim(-0.02, 1.02)
    series = [("pilot_val candidate valid rate, DDPM (K=4)", "pilot", lambda r, w: r[w]["val_K4"]["candidate_valid_rate"], False),
              ("pilot_val noise-prediction MSE at t=1, DDPM", "pilot", lambda r, w: r[w]["loss_t"]["1"], True),
              ("8-scene overfit: candidate valid rate on train scenes (K=4)", "overfit",
               lambda r, w: r[w]["val_K4"]["candidate_valid_rate"], False)]
    for col, (title, block, fn, logy) in enumerate(series):
        ax = axes[1, col]
        for (sch, w), (color, ls) in style.items():
            rows = reps.get(sch, {}).get(block, {}).get("ddpm")
            if rows:
                ax.plot([r["update"] for r in rows], [fn(r, w) for r in rows], color=color, linestyle=ls,
                        marker="o", markersize=3, label=label[(sch, w)])
        ax.set_title(title, fontsize=10)
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.02, 1.02)
    for ax in axes.ravel():
        ax.set_xlabel("update")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("E1 extended pilot: number of updates, EMA of weights, learning-rate decay "
                 "(200 pilot scenes, eval on 100 pilot_val scenes)")
    fig.tight_layout()
    fig.savefig(out / "e1_extend.png", dpi=140)
    plt.close(fig)

    L = ["## 연장 파일럿: 업데이트 수, EMA, 학습률 감쇠", "",
         "여유 열은 마지막 반복의 후보를 장애물 여유로 나눈 비율이다: 통과 / 0.005 미만으로 스침 / "
         "팽창 영역 침범 / 실제 장애물 관통.", "",
         "| 모델 | 학습률 | 가중치 | 갱신 | 검증 손실 | t=1 손실 | val 성공률 | val 후보 유효율 | 학습 장면 성공률 | 길이 비 | 여유 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for kind in ("ddpm", "single", "twohead"):
        for sch, rep in reps.items():
            rows = rep["pilot"].get(kind, [])
            for r in rows:
                if r["update"] not in (20000, 60000, 100000, rep["updates"]):
                    continue
                for w in ("raw", "ema"):
                    for K in ((2, 4) if kind == "ddpm" else (DEFAULT_K[kind],)):
                        e, m = r[w][f"val_K{K}"], r[w][f"val_K{K}"]["margin"]
                        tr = r[w]["train_K"]["success_rate"] if K == DEFAULT_K[kind] else None
                        L.append(f"| {kind} K={K} | {sch} | {w} | {r['update']} | {_f(r[w]['val_loss'], 5)} | "
                                 f"{_f(r[w].get('loss_t', {}).get('1'), 4)} | {_f(e['success_rate'])} | "
                                 f"{_f(e['candidate_valid_rate'])} | {_f(tr)} | {_f(e['length_ratio_mean'], 4)} | "
                                 f"{_f(m['clear'], 2)} / {_f(m['graze_lt_0.005'], 2)} / "
                                 f"{_f(m['inflated_zone'], 2)} / {_f(m['inside_obstacle'], 2)} |")
    L += ["", "### 8장면 과적합 DDPM (학습 장면에서 K=4 생성, 복원은 t=1과 t=64)", "",
          "| 학습률 | 가중치 | 갱신 | t=1 손실 | 장면 성공률 | 후보 유효율 | 두 방향 확보 | 복원 유효율 t=1 | 복원 RMSE t=1 | 복원 유효율 t=64 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sch, rep in reps.items():
        for r in rep["overfit"]["ddpm"]:
            if r["update"] not in (rep["overfit_updates"] // 5, rep["overfit_updates"] // 2, rep["overfit_updates"]):
                continue
            for w in ("raw", "ema"):
                e, rs = r[w]["val_K4"], {x["t"]: x for x in r[w]["restore"]}
                L.append(f"| {sch} | {w} | {r['update']} | {_f(r[w]['loss_t']['1'], 4)} | {_f(e['success_rate'])} | "
                         f"{_f(e['candidate_valid_rate'])} | {_f(e['both_sides_covered_rate'])} | "
                         f"{_f(rs[1]['valid_rate'])} | {_f(rs[1]['rmse_mean'], 4)} | {_f(rs[64]['valid_rate'])} |")
    (out / "e1_extend_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pilot = out / "pilot.json"
    if pilot.exists() and "constant" in reps:           # 같은 설정의 20,000회가 파일럿과 같은지 확인
        ref = {c["update"]: c for c in json.loads(pilot.read_text(encoding="utf-8"))["models"]["ddpm"]["curve"]}
        mine = {r["update"]: r for r in reps["constant"]["pilot"].get("ddpm", [])}
        if 20000 in ref and 20000 in mine:
            print("reproduce check @20000 (pilot vs extend): success",
                  ref[20000]["val"]["success_rate"], mine[20000]["raw"]["val_K2"]["success_rate"],
                  "candidate valid", ref[20000]["val"]["candidate_valid_rate"],
                  mine[20000]["raw"]["val_K2"]["candidate_valid_rate"])
    print("wrote", [p.name for p in (out / "e1_extend.png", out / "e1_extend_tables.md")])


def main():
    """학습 실행 또는 보고서 생성."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--schedules", nargs="+", choices=["constant", "cosine"], default=["constant"])
    parser.add_argument("--kinds", nargs="+", default=["ddpm", "single", "twohead"])
    parser.add_argument("--updates", type=int, default=200000)
    parser.add_argument("--eval-every", type=int, default=20000)
    parser.add_argument("--overfit-updates", type=int, default=100000)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    main_report(args) if args.report else main_train(args)


if __name__ == "__main__":
    main()
