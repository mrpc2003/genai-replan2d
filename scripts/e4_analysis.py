"""E4 실패 분석(테스트 기록 재사용, 동결 계획·모델은 바꾸지 않는다).

1) 장애물 폭 구간별 100 ms 성공률(ID+OOD를 폭 축 하나에 놓음)
2) 열린 통로 여유 구간별 성공률
3) 선택 경로 길이 / 기하 계획기 경로 길이(같은 장면), 선택 경로 여유
4) 장애물을 지나는 DDPM 후보가 장애물의 어느 x 위치에서 겹치는지(시드 11, 반복 0을 기록과 같은 난수로 재생성)

사용법(서버, project/):
    python scripts/e4_analysis.py --data ../data --runs ../runs/e2 --e2 results/e2 --e3 results/e3 --e4 results/e4 \\
        --out results/e4 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import timed_eval as te  # noqa: E402
from replan2d.config import R  # noqa: E402
from replan2d.data import load_split  # noqa: E402
from replan2d.diffusion import cosine_schedule  # noqa: E402
from replan2d.evaluate import generate_candidates, judge_scene  # noqa: E402
from replan2d.geometry import corridor_gaps  # noqa: E402
from replan2d.train import load_checkpoint  # noqa: E402

SPLITS = ("id_test", "ood_test")
WIDTH_BINS = np.array([0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36])
B = 100.0


def width(sc):
    o = sc.obstacle_after
    return float(o[2] - o[0])


def open_gap(sc):
    """열린 방향 통로 여유 중 가장 좁은 값(양쪽 장면은 두 방향 중 작은 값)."""
    up, down = corridor_gaps(sc.obstacle_after)
    return min({"up": up, "down": down}[s] for s in sc.feasible_sides)


def scene_success(recs, budget):
    """(cfg, scene_id) → 시드 안 반복 평균 후 시드 평균 성공."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in recs:
        acc[(r["cfg"], r["scene_id"])][r["seed"]].append(te.outcome(r, budget) == "success")
    return {k: float(np.mean([np.mean(v) for v in d.values()])) for k, d in acc.items()}


def penetration_x(sc, path, n=40):
    """팽창 장애물 안에 들어간 점들의 x 위치를 장애물 폭으로 정규화(0 = 왼쪽 모서리, 1 = 오른쪽)."""
    x1, y1, x2, y2 = sc.obstacle_after
    p = np.asarray(path, dtype=np.float64)
    t = np.linspace(0, 1, n, endpoint=False)[None, :, None]
    dense = (p[:-1, None, :] * (1 - t) + p[1:, None, :] * t).reshape(-1, 2)
    inside = (dense[:, 0] > x1 - R) & (dense[:, 0] < x2 + R) & (dense[:, 1] > y1 - R) & (dense[:, 1] < y2 + R)
    if not inside.any():
        return None
    return float(np.mean((dense[inside, 0] - x1) / (x2 - x1)))


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "runs", "e2", "e3", "e4", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    plan = json.loads((Path(a.e3) / "frozen_plan.json").read_text())
    sel = json.loads((Path(a.e2) / "selection.json").read_text())["selection"]
    cfgs = plan["test_cfgs"]
    scenes, recs = {}, []
    for split in SPLITS:
        for s in load_split(Path(a.data) / split)[0]:
            scenes[s.scene_id] = s
        recs += te.read_records(Path(a.e4) / f"{split}_records.jsonl.gz")
    succ = scene_success(recs, B)
    out = {"budget_ms": B, "width_bins": WIDTH_BINS.tolist()}

    # 1) 폭 구간
    wtab = {}
    for c in cfgs:
        row = []
        for lo, hi in zip(WIDTH_BINS[:-1], WIDTH_BINS[1:]):
            ids = [sid for sid, s in scenes.items() if lo <= width(s) < hi]
            row.append({"lo": float(lo), "hi": float(hi), "n": len(ids),
                        "success": float(np.mean([succ[(c, sid)] for sid in ids])) if ids else None})
        wtab[c] = row
    out["by_width"] = wtab

    # 2) 통로 여유 구간(전체 장면 사분위)
    gaps = np.array([open_gap(s) for s in scenes.values()])
    qs = np.quantile(gaps, [0, 0.25, 0.5, 0.75, 1.0])
    qs[-1] += 1e-9
    gtab = {}
    for split in SPLITS:
        for c in cfgs:
            row = []
            for lo, hi in zip(qs[:-1], qs[1:]):
                ids = [sid for sid, s in scenes.items() if s.split == split and lo <= open_gap(s) < hi]
                row.append({"lo": float(lo), "hi": float(hi), "n": len(ids),
                            "success": float(np.mean([succ[(c, sid)] for sid in ids])) if ids else None})
            gtab[f"{split}|{c}"] = row
    out["gap_quartiles"] = qs.tolist()
    out["by_gap"] = gtab

    # 3) 경로 길이 비율·여유
    plen = {r["scene_id"]: r["selected_length"] for r in recs if r["cfg"] == "planner" and r["repeat"] == 0}
    qual = {}
    for split in SPLITS:
        for c in cfgs:
            ratio = [r["selected_length"] / plen[r["scene_id"]] for r in recs
                     if r["cfg"] == c and r["valid"] and r["called"] and r["scene_id"].startswith(split)]
            clr = [r["selected_clearance"] for r in recs
                   if r["cfg"] == c and r["valid"] and r["called"] and r["scene_id"].startswith(split)]
            qual[f"{split}|{c}"] = {"n": len(ratio),
                                   "length_ratio_p50": float(np.median(ratio)),
                                   "length_ratio_p95": float(np.quantile(ratio, 0.95)),
                                   "clearance_p5": float(np.quantile(clr, 0.05)),
                                   "clearance_p50": float(np.median(clr))}
    out["path_quality"] = qual

    # 4) 장애물 교차 후보의 겹침 위치(최종 DDPM, 시드 11, 반복 0, DDPM 64단계 K=4)
    sched = cosine_schedule(64)
    model = load_checkpoint(Path(a.runs) / sel["ddpm"]["checkpoints"]["11"], a.device, use_ema=True)[0]
    pen = {}
    for split in SPLITS:
        xs, n_cross, n_all = [], 0, 0
        ref = {r["scene_id"]: r for r in recs if r["cfg"] == "ddpm-ddpm64-K4" and r["seed"] == 11 and r["repeat"] == 0
               and r["scene_id"].startswith(split)}
        for sid, r in sorted(ref.items()):
            sc = scenes[sid]
            paths = generate_candidates("ddpm", model, [sc], 4, sampler="ddpm", S=64, sched=sched,
                                        eval_seed=plan["test_eval_seed"], repeat=0, device=a.device)[0]
            res = judge_scene(sc, paths)
            if res["cand_tags"] != r["cand_tags"]:
                raise SystemExit(f"재생성 판정이 기록과 다름: {sid}")
            for p, tags in zip(paths, res["cand_tags"]):
                n_all += 1
                if "obstacle" in tags:
                    n_cross += 1
                    x = penetration_x(sc, p)
                    if x is not None:
                        xs.append(x)
        xs = np.array(xs)
        pen[split] = {"n_candidates": n_all, "n_obstacle": n_cross, "x_norm": xs.tolist(),
                      "edge_share": float(np.mean((xs < 0.25) | (xs > 0.75))) if len(xs) else None}
    out["penetration"] = pen
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "e4_analysis.json").write_text(json.dumps(out, indent=1))

    # 그림
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    mids = (WIDTH_BINS[:-1] + WIDTH_BINS[1:]) / 2
    for c in cfgs:
        y = [r["success"] if r["success"] is not None else np.nan for r in wtab[c]]
        axes[0].plot(mids, y, marker="o", label=c)
    axes[0].axvspan(0.12, 0.22, color="gray", alpha=0.12)
    axes[0].axvspan(0.26, 0.34, color="tab:red", alpha=0.08)
    axes[0].text(0.125, 0.03, "training widths (ID)", fontsize=8)
    axes[0].text(0.265, 0.03, "OOD widths", fontsize=8)
    axes[0].set(xlabel="obstacle width", ylabel="success within 100 ms (seed mean)", ylim=(0, 1.03),
                title="(a) success vs obstacle width")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 0.08))
    bins = np.linspace(-0.25, 1.25, 31)
    for split, col in zip(SPLITS, ("tab:blue", "tab:red")):
        xs = np.array(pen[split]["x_norm"])
        axes[1].hist(xs, bins=bins, alpha=0.5, color=col, density=True,
                     label=f"{split} ({pen[split]['n_obstacle']}/{pen[split]['n_candidates']} candidates)")
    axes[1].axvline(0, color="k", linewidth=0.8)
    axes[1].axvline(1, color="k", linewidth=0.8)
    axes[1].set(xlabel="where the candidate overlaps the inflated obstacle (0 = left edge, 1 = right edge)",
                ylabel="density", title="(b) DDPM 64-step K=4 candidates that hit the obstacle")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(a.out) / "e4_width.png", dpi=140)
    plt.close(fig)

    # 표
    L = ["# E4 실패 분석", "", f"예산 {B:g} ms, 장면 점수 = 시드 안 반복 평균 → 시드 평균. 테스트 기록을 다시 읽기만 했고 동결 계획은 바꾸지 않았다.", "",
         "## 장애물 폭 구간별 성공률(ID·OOD 합침)", "",
         "| 구성 | " + " | ".join(f"{r['lo']:.2f}~{r['hi']:.2f} (n={r['n']})" for r in wtab[cfgs[0]]) + " |",
         "|---|" + "---|" * len(wtab[cfgs[0]])]
    for c in cfgs:
        L.append(f"| {c} | " + " | ".join("-" if r["success"] is None else f"{r['success']:.3f}" for r in wtab[c]) + " |")
    L += ["", "## 열린 통로 여유 사분위별 성공률", "",
          "| 분할 | 구성 | " + " | ".join(f"{lo:.3f}~{hi:.3f}" for lo, hi in zip(qs[:-1], qs[1:])) + " |",
          "|---|---|" + "---|" * 4]
    for split in SPLITS:
        for c in cfgs:
            L.append(f"| {split} | {c} | " + " | ".join(
                "-" if r["success"] is None else f"{r['success']:.3f} (n={r['n']})" for r in gtab[f"{split}|{c}"]) + " |")
    L += ["", "## 선택 경로 품질(모델을 호출해 유효 경로를 반환한 경우)", "",
          "| 분할 | 구성 | 경로 수 | 길이/계획기 p50 | 길이/계획기 p95 | 여유 p5 | 여유 p50 |", "|---|---|---|---|---|---|---|"]
    for split in SPLITS:
        for c in cfgs:
            q = qual[f"{split}|{c}"]
            L.append(f"| {split} | {c} | {q['n']} | {q['length_ratio_p50']:.3f} | {q['length_ratio_p95']:.3f} | "
                     f"{q['clearance_p5']:.4f} | {q['clearance_p50']:.4f} |")
    L += ["", "## 장애물 교차 후보의 겹침 위치(DDPM 64단계 K=4, 시드 11, 반복 0)", "",
          "| 분할 | 전체 후보 | 장애물 교차 | 모서리 근처(0~0.25 또는 0.75~1) 비율 |", "|---|---|---|---|"]
    for split in SPLITS:
        p = pen[split]
        L.append(f"| {split} | {p['n_candidates']} | {p['n_obstacle']} | "
                 f"{'-' if p['edge_share'] is None else f'{p['edge_share']:.3f}'} |")
    (Path(a.out) / "e4_analysis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
