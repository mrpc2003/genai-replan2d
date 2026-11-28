"""보고서 그림(컬러). 보고서 문서는 흑백 디자인이지만 그림은 색으로 후보·판정을 구분한다.

  fig1.png : (a) 2D 점 로봇, 64단계 DDPM 역확산 중 각 단계의 깨끗한 경로 추정(z0 hat)과 최종 후보
             (b) 2D val의 추론 구성별 지연 중앙값 대 성공률(샘플러·S·K)
  fig2.png : 로봇 팔 OOD 한 장면의 Isaac Sim 렌더(Diffusion, Two-head MLP, Lula RRT)

(a)는 후보마다 색을 두고 최종 칸에서 실선 = 유효, 점선 = 탈락, 굵은 선 = 선택으로 표시한다. 시작은 검은 점, 목표는 노란 점
(로봇 팔 렌더와 같은 색). (a)는 기존 그림(results/e4/e4_denoise.png 첫 행)과 같은 장면·체크포인트·초기 노이즈로 다시 그린다.
2D 체크포인트와 id_test 데이터는 저장소 밖(.gitignore)에 있어 경로를 인자로 받는다. 체크포인트는 동결 계획의
SHA-256과 대조한다.

사용:
  uv run --with torch --with numpy --with matplotlib --with pillow python scripts/report_figs.py \
      --runs <runs/e2> --data <data> [--out report/figs]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from replan2d.config import R  # noqa: E402
from replan2d.data import load_split, scene_condition, z_to_path  # noqa: E402
from replan2d.diffusion import cosine_schedule, sample_ddpm  # noqa: E402
from replan2d.evaluate import candidate_noise, judge_scene  # noqa: E402
from replan2d.geometry import inflate  # noqa: E402
from replan2d.train import load_checkpoint  # noqa: E402

KIT = Path(os.environ.get("KMU_KIT", Path.home() / "Developer/kmu-report-template"))
for _f in ("NanumGothic-Regular.ttf", "NanumGothic-Bold.ttf"):
    font_manager.fontManager.addfont(str(KIT / "fonts" / _f))
plt.rcParams.update({"font.family": "NanumGothic", "axes.unicode_minus": False, "font.size": 7.0,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
                     "xtick.labelsize": 6.4, "ytick.labelsize": 6.4})

INK, GOAL = "#222222", "#d9bf1a"
CAND = ["#1f77b4", "#d62728", "#9467bd", "#8c8c1a"]  # 후보 4개(기존 그림과 같은 색)
MM = 1 / 25.4
SHOW = [(63, "reverse step 1 (t=64)"), (32, "step 32 (t=33)"), (16, "step 48 (t=17)")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def first_both_scene(scenes):
    return next(s for s in scenes if s.scene_type == "both")  # e4_figs._pick의 첫 장면과 같다


def draw_scene(ax, sc):
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, linewidth=0.6))
    x1, y1, x2, y2 = sc.obstacle_after
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, facecolor="#8e8e8e", edgecolor="none"))
    x1, y1, x2, y2 = inflate(sc.obstacle_after)
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#555555", linewidth=0.5,
                           linestyle=(0, (2, 1.5))))
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_ends(ax, sc):
    ax.plot(*sc.hand_xy, "o", ms=3.6, mfc=INK, mec=INK, mew=0.6, zorder=6)
    ax.plot(*sc.goal_xy, "o", ms=3.8, mfc=GOAL, mec=INK, mew=0.5, zorder=6)


def style(k, res, final):
    """후보 k의 선 모양. 색은 후보별, 최종 칸에서만 선 모양이 판정(유효·선택·탈락)을 나타낸다."""
    if not final:
        return dict(color=CAND[k], linestyle="-", linewidth=0.8)
    if not res["cand_valid"][k]:
        return dict(color=CAND[k], linestyle=(0, (2.2, 1.4)), linewidth=0.9)
    return dict(color=CAND[k], linestyle="-", linewidth=1.8 if res["selected"] == k else 0.9)


def fig1(a, out):
    plan = json.loads((ROOT / "results/e3/frozen_plan.json").read_text())
    sel = json.loads((ROOT / "results/e2/selection.json").read_text())["selection"]["ddpm"]
    ck = Path(a.runs) / sel["checkpoints"]["11"]
    assert sha(ck) in (ROOT / "results/e3/frozen_plan.json").read_text(), "체크포인트 해시가 동결 계획과 다르다"
    model = load_checkpoint(ck, "cpu", use_ema=True)[0]
    sched = cosine_schedule(64)
    sc = first_both_scene(load_split(Path(a.data) / "id_test")[0])
    K = 4
    cond = torch.tensor(scene_condition(sc), dtype=torch.float32)[None].repeat(K, 1)
    noise = [candidate_noise(plan["test_eval_seed"], sc.scene_id, 0, k) for k in range(K)]
    z = torch.tensor(np.stack([n[0] for n in noise]))
    step = torch.tensor(np.stack([n[1] for n in noise], axis=1))
    with torch.no_grad():
        z0, traj = sample_ddpm(model, cond, z, step, sched, return_trajectory=True)
    by_t = {s["t_idx"]: s["z0_hat"].numpy().astype(np.float64) for s in traj}
    final = [z_to_path(v, sc.hand_xy, sc.goal_xy) for v in z0.numpy().astype(np.float64)]
    res = judge_scene(sc, final)

    fig = plt.figure(figsize=(170 * MM, 44 * MM), dpi=300)
    gs = fig.add_gridspec(1, 4, left=0.005, right=0.655, top=0.80, bottom=0.03, wspace=0.07)
    fig.text(0.005, 0.975, "(a) 2D point robot: step별 clean path 추정치 $\\hat{z}_0$", fontsize=7.4, va="top")
    for i, (t_idx, title) in enumerate(SHOW + [(None, f"최종 후보 (K={K})")]):
        ax = fig.add_subplot(gs[0, i])
        draw_scene(ax, sc)
        paths = final if t_idx is None else [z_to_path(v, sc.hand_xy, sc.goal_xy) for v in by_t[t_idx]]
        order = sorted(range(K), key=lambda k: (res["selected"] == k, res["cand_valid"][k]))  # 선택 경로를 맨 위에
        for k in order:
            p = paths[k]
            ax.plot(p[:, 0], p[:, 1], marker=".", ms=1.6 if t_idx is not None else 2.0, **style(k, res, t_idx is None))
        draw_ends(ax, sc)
        ax.set_title(title, fontsize=6.6, pad=1.5)
    # (b) val 지연-성공률
    e3 = json.loads((ROOT / "results/e3/val_summary.json").read_text())
    ax = fig.add_axes([0.725, 0.215, 0.265, 0.585])
    fig.text(0.685, 0.975, "(b) 2D val: latency 대 성공률", fontsize=7.4, va="top")
    series = [("ddim8", "DDIM 8 step", "o", "#17becf"), ("ddim16", "DDIM 16 step", "s", "#1f77b4"),
              ("ddim32", "DDIM 32 step", "^", "#9467bd"), ("ddpm64", "DDPM 64 step", "D", "#d62728")]
    for key, lab, mk, col in series:
        xs = [e3[f"ddpm-{key}-K{k}"]["latency_ms"]["p50"] for k in (1, 2, 4)]
        ys = [e3[f"ddpm-{key}-K{k}"]["success_100"]["mean"] * 100 for k in (1, 2, 4)]
        ax.plot(xs, ys, "-", color=col, linewidth=0.8, marker=mk, ms=2.8, mfc=col, mec=col, label=lab)
    for key, k, dx, va in (("ddpm64", 1, 1.06, "top"), ("ddpm64", 4, 1.06, "bottom"), ("ddim8", 1, 1.07, "top"),
                           ("ddim8", 4, 1.0, "bottom")):
        v = e3[f"ddpm-{key}-K{k}"]
        ax.text(v["latency_ms"]["p50"] * dx, v["success_100"]["mean"] * 100 + (-0.4 if k == 1 else 0.9 if dx == 1 else 0.5),
                f"K={k}", fontsize=5.6, ha="center" if dx == 1 else "left" if dx > 1 else "right", va=va, color="#333333")
    for key, lab, mk in (("twohead", "Two-head\nMLP", "x"), ("planner", "Geometric\nPlanner", "+")):
        v = e3[key]   # 범례 대신 점 옆에 바로 적는다(영문 이름이 길어 범례가 DDIM 8 step 점과 겹침)
        x, y = v["latency_ms"]["p50"], v["success_100"]["mean"] * 100
        ax.plot(x, y, mk, color=INK, ms=4.0, mew=0.9)
        ax.text(x * 1.12, y, lab, fontsize=5.3, ha="left", va="center", color=INK, linespacing=0.95)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax.set_xlim(0.33, 16)
    ax.set_ylim(81, 101)
    ax.set_yticks([85, 90, 95, 100])
    ax.set_xlabel("latency 중앙값 (ms, log scale)", fontsize=6.4, labelpad=1)
    ax.set_ylabel("성공률 (%)", fontsize=6.4, labelpad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e2e2e2", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=5.3, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0), handlelength=1.1,
              handletextpad=0.4,
              borderaxespad=0.2, labelspacing=0.22, ncol=1)
    # 범례: (a)
    hd = [Line2D([], [], color="#555555", lw=1.8, label="선택"), Line2D([], [], color="#555555", lw=0.9, label="유효"),
          Line2D([], [], color="#555555", lw=0.9, ls=(0, (2.2, 1.4)), label="탈락(최종 칸)"),
          Line2D([], [], marker="o", ls="", ms=3.4, mfc=INK, mec=INK, label="시작"),
          Line2D([], [], marker="o", ls="", ms=3.6, mfc=GOAL, mec=INK, mew=0.5, label="목표"),
          Rectangle((0, 0), 1, 1, facecolor="#8e8e8e", label="장애물")]
    fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.0, 0.915), ncol=6, fontsize=6.0, frameon=False,
               handlelength=1.6, columnspacing=1.1, handletextpad=0.4)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig1.png", dpi=300)
    plt.close(fig)
    return dict(scene=sc.scene_id, valid=res["cand_valid"], selected=res["selected"])


def fig2(a, out, p3=ROOT / "results/p3v2"):
    scene = json.loads((p3 / "fig_scene.json").read_text())["scene"]
    main = json.loads((p3 / "frozen_plan.json").read_text())["budget_mapping"]["100"]["cfg"]
    cands = {r["scene_id"]: r for r in json.loads((p3 / "fig_candidates.json").read_text())}[scene]
    crop = tuple(json.loads((p3 / "render_fig/camera.json").read_text())["crop"])
    ims = [Image.open(p3 / "render_fig" / f"{scene}_{m}.png").crop(crop) for m in (main, "twohead", "rrt")]

    def nv(m):
        v = cands["methods"][m]["cand_valid"]
        return sum(v), len(v)

    (v8, k8), (v2, k2) = nv(main), nv("twohead")
    titles = [f"(a) Diffusion: 후보 {k8}개 중 유효 {v8}개", f"(b) Two-head MLP: 후보 {k2}개 중 유효 {v2}개",
              "(c) Lula RRT: 반환 경로"]
    fig = plt.figure(figsize=(170 * MM, 38 * MM), dpi=300)
    gs = fig.add_gridspec(1, 3, left=0.0, right=1.0, top=0.88, bottom=0.135, wspace=0.025)
    for i, (im, t) in enumerate(zip(ims, titles)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(t, fontsize=7.0, loc="left", pad=2)
    hd = [Line2D([], [], marker="o", ls="", ms=3.4, color=c, label=lab) for c, lab in
          (("#1a59f2", "벽 위로 넘는 후보"), ("#0da640", "벽 옆으로 도는 후보"), ("#e62626", "collision check 탈락"),
           ("#8c26bf", "RRT"), ("#222222", "시작"), ("#d9bf1a", "목표"))]
    fig.legend(handles=hd, loc="lower center", ncol=6, fontsize=6.2, frameon=False, bbox_to_anchor=(0.5, -0.01),
               columnspacing=1.3, handletextpad=0.3)
    fig.savefig(out / "fig2.png", dpi=300)
    plt.close(fig)
    return dict(scene=scene, diffusion=(v8, k8), twohead=(v2, k2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="2D 학습 결과 폴더(runs/e2)")
    ap.add_argument("--data", required=True, help="2D 데이터 폴더(id_test/ 포함)")
    ap.add_argument("--out", default=str(ROOT / "report/figs"))
    a = ap.parse_args()
    out = Path(a.out)
    print("fig1", fig1(a, out))
    print("fig2", fig2(a, out))
