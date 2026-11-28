"""E2 체크포인트 선택: 검증 분할(val)로 모델별 업데이트 수를 하나 골라 고정한다.

결정(우현, 11-21): 세 모델 모두 40만 회 학습, 2만 회마다 저장, EMA 0.999 가중치 사용, 학습률 고정.
선택 규칙(테스트를 열기 전에 동결):
  - 모델마다 기준 구성 하나로 모든 체크포인트를 val에서 평가한다.
    DDPM: 64단계 DDPM 샘플러, K=2, 추론 반복 3회. 두 후보 MLP: K=2. 단일 MLP: K=1(결정적이라 반복 1회).
  - 세 시드(11, 29, 47)의 평균 val 성공률이 가장 높은 업데이트 수를 고른다. 동률이면 더 적은 업데이트를 고른다.
  - 같은 업데이트 수를 세 시드에 공통으로 쓴다(시드별로 따로 고르지 않는다).
테스트 분할(id_test, ood_test)은 이 스크립트에서 읽지 않는다.

사용법(서버):
    python scripts/e2_select.py --data ../data --runs ../runs/e2 --out results/e2 --device cuda:0 --kinds ddpm
    python scripts/e2_select.py --data ../data --runs ../runs/e2 --out results/e2 --device cuda:1 --kinds single twohead
    python scripts/e2_select.py --runs ../runs/e2 --out results/e2 --report
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from exp_common import env_info, evaluate_config, git_rev, planner_lengths  # noqa: E402
from replan2d.data import DemoSet, load_split  # noqa: E402
from replan2d.diffusion import cosine_schedule  # noqa: E402
from replan2d.train import load_checkpoint  # noqa: E402

KINDS = ("ddpm", "single", "twohead")
SEEDS = (11, 29, 47)
BASE = {"ddpm": dict(K=2, repeats=3), "single": dict(K=1, repeats=1), "twohead": dict(K=2, repeats=1)}
EVAL_SEED = 2611                      # val 후보 난수. 테스트 평가에는 다른 값을 쓴다.
RULE = ("모델마다 기준 구성(DDPM 64단계 K=2 반복 3, 두 후보 MLP K=2, 단일 MLP K=1)으로 2만 회 간격 EMA 체크포인트를 "
        "val에서 평가하고, 세 시드 평균 성공률이 가장 높은 업데이트 수를 고른다. 동률이면 적은 업데이트. "
        "세 시드에 같은 업데이트 수를 쓴다. 테스트 분할은 읽지 않는다.")


def curve_path(out, kind, seed):
    return Path(out) / f"val_curve_{kind}_s{seed}.json"


def evaluate_run(kind, seed, runs, val, plen, sched, device, out):
    """한 실행의 모든 체크포인트(EMA)를 val에서 평가해 파일로 남긴다. 이미 있으면 건너뛴다."""
    path = curve_path(out, kind, seed)
    if path.exists():
        return json.loads(path.read_text())
    run_dir = Path(runs) / f"{kind}_s{seed}"
    rows = []
    for ckpt in sorted(run_dir.glob("ckpt_*.pt")):
        model, meta = load_checkpoint(ckpt, device, use_ema=True)
        t0 = time.perf_counter()
        ev = evaluate_config(kind, model, val.scenes, BASE[kind]["K"], sampler="ddpm", S=64, sched=sched,
                             repeats=BASE[kind]["repeats"], device=device, eval_seed=EVAL_SEED,
                             planner_len=plen)
        ev["update"] = meta["update"]
        ev["eval_seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(ev)
        print(kind, seed, meta["update"], f"success={ev['success_rate']:.3f}",
              f"cand_valid={ev['candidate_valid_rate']:.3f}", flush=True)
    summary = json.loads((run_dir / "summary.json").read_text())
    val_log = [json.loads(x) for x in (run_dir / "val_log.jsonl").read_text().splitlines()]
    res = {"kind": kind, "seed": seed, "base_config": BASE[kind], "eval_seed": EVAL_SEED, "rows": rows,
           "train_summary": summary, "val_loss": val_log}
    path.write_text(json.dumps(res, ensure_ascii=False))
    return res


def select(out):
    """세 시드 평균 val 성공률로 모델별 업데이트 수를 고른다."""
    sel = {}
    for kind in KINDS:
        curves = [json.loads(curve_path(out, kind, s).read_text()) for s in SEEDS]
        ups = [r["update"] for r in curves[0]["rows"]]
        assert all([r["update"] for r in c["rows"]] == ups for c in curves), "시드 간 체크포인트 목록이 다름"
        mean = [float(np.mean([c["rows"][i]["success_rate"] for c in curves])) for i in range(len(ups))]
        best = max(range(len(ups)), key=lambda i: (round(mean[i], 9), -ups[i]))
        sel[kind] = {"update": ups[best], "val_success_mean": mean[best],
                     "val_success_by_seed": {s: c["rows"][best]["success_rate"] for s, c in zip(SEEDS, curves)},
                     "base_config": BASE[kind],
                     "checkpoints": {s: f"{kind}_s{s}/ckpt_{ups[best]:06d}.pt" for s in SEEDS},
                     "weights": "ema"}
    return sel


def fmt(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def report(runs, out):
    out = Path(out)
    sel = select(out)
    (out / "selection.json").write_text(json.dumps({"rule": RULE, "selection": sel, "code_rev": git_rev()},
                                                   ensure_ascii=False, indent=1))
    lines = ["# E2 본 학습과 체크포인트 선택", "",
             "세 모델 × 시드 11, 29, 47. 40만 회, 2만 회마다 저장, EMA 0.999, 학습률 3e-4 고정. "
             "평가는 val 300장면(양쪽 150, 위 75, 아래 75), EMA 가중치.", "",
             "## 선택 결과(테스트 전 동결)", "",
             "| 모델 | 기준 구성 | 선택 업데이트 | val 성공률 평균 | 시드 11 / 29 / 47 |", "|---|---|---|---|---|"]
    for kind, s in sel.items():
        b = s["base_config"]
        by = " / ".join(fmt(s["val_success_by_seed"][k]) for k in SEEDS)
        lines.append(f"| {kind} | K={b['K']}, 반복 {b['repeats']} | {s['update']:,} | "
                     f"{fmt(s['val_success_mean'])} | {by} |")
    lines += ["", "## 학습 비용", "", "| 모델 | 파라미터 수 | 시드별 학습 시간(초) | 마지막 학습 손실 | 마지막 val 손실(EMA) |",
              "|---|---|---|---|---|"]
    for kind in KINDS:
        cs = [json.loads(curve_path(out, kind, s).read_text()) for s in SEEDS]
        sec = " / ".join(f"{c['train_summary']['train_seconds']:.0f}" for c in cs)
        tl = " / ".join(fmt(c['train_summary']['train_loss'], 4) for c in cs)
        vl = " / ".join(fmt(c['val_loss'][-1]['ema']['loss'], 4) for c in cs)
        lines.append(f"| {kind} | {cs[0]['train_summary']['parameter_count']:,} | {sec} | {tl} | {vl} |")
    lines += ["", "## 업데이트 수별 val 성공률(세 시드 평균, EMA)", ""]
    ups = None
    table = {}
    for kind in KINDS:
        cs = [json.loads(curve_path(out, kind, s).read_text()) for s in SEEDS]
        ups = [r["update"] for r in cs[0]["rows"]]
        table[kind] = cs
    lines += ["| 업데이트 | " + " | ".join(f"{k} 성공 | {k} 후보 유효" for k in KINDS) + " |",
              "|---|" + "---|" * (2 * len(KINDS))]
    for i, u in enumerate(ups):
        cells = []
        for kind in KINDS:
            cs = table[kind]
            cells.append(fmt(np.mean([c["rows"][i]["success_rate"] for c in cs])))
            cells.append(fmt(np.mean([c["rows"][i]["candidate_valid_rate"] for c in cs])))
        lines.append(f"| {u // 1000}k | " + " | ".join(cells) + " |")
    lines += ["", "## 선택 체크포인트의 장면 유형별 val 결과(세 시드 평균)", "",
              "| 모델 | 양쪽 성공 | 위쪽만 성공 | 아래쪽만 성공 | 양쪽 장면 두 방향 확보 | 같은 방향 반복 | 길이/계획기 |",
              "|---|---|---|---|---|---|---|"]
    for kind, s in sel.items():
        cs = table[kind]
        i = ups.index(s["update"])
        rr = [c["rows"][i] for c in cs]

        def m(f):
            v = [f(r) for r in rr]
            v = [x for x in v if x is not None]
            return float(np.mean(v)) if v else None
        lines.append(f"| {kind} | {fmt(m(lambda r: r['success_by_type'].get('both')))} | "
                     f"{fmt(m(lambda r: r['success_by_type'].get('up_only')))} | "
                     f"{fmt(m(lambda r: r['success_by_type'].get('down_only')))} | "
                     f"{fmt(m(lambda r: r['both_sides_covered_rate']))} | "
                     f"{fmt(m(lambda r: r['same_side_repeat_rate']))} | {fmt(m(lambda r: r['length_ratio_mean']))} |")
    (out / "e2_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.report:
        report(a.runs, a.out)
        return
    val = DemoSet(*load_split(Path(a.data) / "val"))
    plen = planner_lengths(val.scenes)
    sched = cosine_schedule(64)
    info = env_info(a.device)
    for kind in a.kinds:
        for seed in SEEDS:
            evaluate_run(kind, seed, a.runs, val, plen, sched, a.device, a.out)
    (Path(a.out) / f"env_{'_'.join(a.kinds)}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
