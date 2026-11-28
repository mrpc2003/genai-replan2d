"""E2~E4 결과 그림. 그림 글자는 영어(서버에 한글 글꼴 없음).

  e2_curves.png    : 업데이트 수별 val 성공률·val 손실(EMA, 세 시드 평균과 범위), 선택 지점
  e3_cost.png      : val에서 12개 DDPM 구성의 지연(p50)과 100 ms 성공률, 기준선
  e4_budget.png    : ID·OOD 테스트의 예산별 성공률(시드 평균, bootstrap 95% 구간)
  e4_compare.png   : 같은 테스트 장면의 방법별 출력(최종 체크포인트, 시드 11)
  e4_denoise.png   : 최종 DDPM의 역확산 과정(64단계, K=4)
  e4_failures.png  : 테스트 기록에서 고른 대표 실패 유형(기록과 같은 난수로 재생성해 판정 일치 확인)

사용법(서버, project/):
    python scripts/e4_figs.py --data ../data --runs ../runs/e2 --e2 results/e2 --e3 results/e3 --e4 results/e4 \\
        --out results/e4 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import timed_eval as te  # noqa: E402
from replan2d.data import load_split, scene_condition, z_to_path  # noqa: E402
from replan2d.diffusion import cosine_schedule, sample_ddpm  # noqa: E402
from replan2d.evaluate import candidate_noise, generate_candidates, judge_scene  # noqa: E402
from replan2d.planner import plan_geometric  # noqa: E402
from replan2d.train import load_checkpoint  # noqa: E402
from replan2d.viz import plot_scene  # noqa: E402

KINDS = ("ddpm", "single", "twohead")
COLORS = {"ddpm": "tab:blue", "single": "tab:orange", "twohead": "tab:green", "planner": "black"}
NAMES = {"ddpm": "DDPM", "single": "single MLP", "twohead": "two-head MLP", "planner": "geometric planner"}
CAND = ["tab:blue", "tab:red", "tab:purple", "tab:olive"]
SAMPLER_COLORS = ["tab:blue", "tab:purple", "tab:cyan", "tab:red"]
DDPM_SHADES = ["tab:blue", "tab:cyan", "tab:purple", "tab:pink", "tab:brown"]
SEEDS = (11, 29, 47)


def fig_e2_curves(e2, out):
    sel = json.loads((Path(e2) / "selection.json").read_text())["selection"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for kind in KINDS:
        cs = [json.loads((Path(e2) / f"val_curve_{kind}_s{s}.json").read_text()) for s in SEEDS]
        ups = np.array([r["update"] for r in cs[0]["rows"]]) / 1000
        acc = np.array([[r["success_rate"] for r in c["rows"]] for c in cs])
        axes[0].plot(ups, acc.mean(0), color=COLORS[kind], marker=".", label=f"{NAMES[kind]} (K={sel[kind]['base_config']['K']})")
        axes[0].fill_between(ups, acc.min(0), acc.max(0), color=COLORS[kind], alpha=0.2)
        axes[0].axvline(sel[kind]["update"] / 1000, color=COLORS[kind], linestyle=":", linewidth=1)
        vl = np.array([[x["ema"]["loss"] for x in c["val_loss"]] for c in cs])
        vu = np.array([x["update"] for x in cs[0]["val_loss"]]) / 1000
        axes[1].plot(vu, vl.mean(0), color=COLORS[kind], label=NAMES[kind])
        axes[1].fill_between(vu, vl.min(0), vl.max(0), color=COLORS[kind], alpha=0.2)
    axes[0].set(xlabel="updates (k)", ylabel="val success rate (EMA weights)", ylim=(0, 1.02),
                title="E2 val success per checkpoint (dotted = selected)")
    axes[1].set(xlabel="updates (k)", ylabel="val loss (EMA weights)", yscale="log", title="E2 val loss")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out) / "e2_curves.png", dpi=140)
    plt.close(fig)


def fig_e3_cost(e3, out):
    """(a) 100 ms 성공률, (b) 지연 p50을 K에 따라 그린다. 선 = 샘플러·단계 수, 수평선 = 기준선."""
    summ = json.loads((Path(e3) / "val_summary.json").read_text())
    plan = json.loads((Path(e3) / "frozen_plan.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    Ks = [1, 2, 4]
    for j, (smp, S) in enumerate(te.SAMPLERS):
        names = [te.cfg_id(dict(kind="ddpm", sampler=smp, S=S, K=K)) for K in Ks]
        y = np.array([summ[n]["success_100"]["mean"] for n in names])
        lo = np.array([summ[n]["success_100"]["min"] for n in names])
        hi = np.array([summ[n]["success_100"]["max"] for n in names])
        lab = f"DDPM sampler, {S} steps" if smp == "ddpm" else f"DDIM, {S} steps"
        col = SAMPLER_COLORS[j]
        axes[0].errorbar(Ks, y, yerr=[y - lo, hi - y], marker="o", capsize=3, color=col, label=lab)
        lat = [summ[n]["latency_ms"]["p50"] for n in names]
        p95 = [summ[n]["latency_ms"]["p95"] for n in names]
        axes[1].plot(Ks, lat, marker="o", color=col, label=f"{lab} (p50)")
        axes[1].plot(Ks, p95, marker="x", color=col, linestyle=":", linewidth=1)
    for n, ls in (("single", "--"), ("twohead", "-."), ("planner", ":")):
        axes[0].axhline(summ[n]["success_100"]["mean"], color=COLORS[n], linestyle=ls, label=NAMES[n])
        axes[1].axhline(summ[n]["latency_ms"]["p50"], color=COLORS[n], linestyle=ls, label=NAMES[n])
    for B in plan["budgets_ms"]:
        axes[1].axhline(B, color="gray", linewidth=0.8)
        axes[1].annotate(f"budget {B:g} ms", (4.0, B), fontsize=7, xytext=(-60, 2), textcoords="offset points")
    axes[0].set(xlabel="candidates K", ylabel="val success within 100 ms", ylim=(-0.02, 1.02),
                title="(a) val success (bars = seed range)")
    axes[1].set(xlabel="candidates K", ylabel="end-to-end latency per scene (ms, log)", yscale="log",
                title="(b) latency (solid p50, dotted p95)")
    for ax in axes:
        ax.set_xticks(Ks)
        ax.grid(alpha=0.3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("E3 inference budget on val: 12 DDPM configurations and baselines")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(Path(out) / "e3_cost.png", dpi=140)
    plt.close(fig)


def fig_e4_budget(e3, e4, out):
    plan = json.loads((Path(e3) / "frozen_plan.json").read_text())
    res = json.loads((Path(e4) / "test_summary.json").read_text())
    budgets = [str(int(b)) for b in plan["budgets_ms"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, split in zip(axes, ("id_test", "ood_test")):
        n_cfg = len(plan["test_cfgs"])
        width = 0.8 / n_cfg
        for j, name in enumerate(plan["test_cfgs"]):
            pts = [res[split]["ci"][name][B] for B in budgets]
            x = np.arange(len(budgets)) + (j - (n_cfg - 1) / 2) * width
            y = [p[0] for p in pts]
            err = [[p[0] - p[1] for p in pts], [p[2] - p[0] for p in pts]]
            color = COLORS[name] if not name.startswith("ddpm") else DDPM_SHADES[j % len(DDPM_SHADES)]
            ax.bar(x, y, width=width, yerr=err, capsize=2, label=name if ax is axes[0] else None, color=color)
        ax.set_xticks(np.arange(len(budgets)), [f"{B} ms" for B in budgets])
        ax.set(title=f"{split}: success within budget", ylim=(0, 1.05))
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("success rate (seed mean, 95% cluster bootstrap)")
    fig.legend(loc="lower center", ncol=len(plan["test_cfgs"]), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(Path(out) / "e4_budget.png", dpi=140)
    plt.close(fig)


def _pick(scenes):
    picked, want = [], {"both": 2, "up_only": 1, "down_only": 1}
    for s in scenes:
        if want.get(s.scene_type, 0) > 0:
            picked.append(s)
            want[s.scene_type] -= 1
    return picked


def _models(e2, runs, device, seed=11):
    sel = json.loads((Path(e2) / "selection.json").read_text())["selection"]
    return {k: load_checkpoint(Path(runs) / sel[k]["checkpoints"][str(seed)], device, use_ema=True)[0] for k in KINDS}


def _draw(ax, sc, paths, res, title=None):
    plot_scene(ax, sc, show_nominal=True, title=title)
    for k, p in enumerate(paths):
        ax.plot(p[:, 0], p[:, 1], marker=".", color=CAND[k % 4],
                linestyle="-" if res["cand_valid"][k] else ":",
                linewidth=2.0 if res["selected"] == k else 1.0)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])


def fig_e4_compare(a, sched, plan, out):
    models = _models(a.e2, a.runs, a.device)
    for split in ("id_test", "ood_test"):
        scenes = _pick(load_split(Path(a.data) / split)[0])
        cols = ["geometric planner", "single MLP (K=1)", "two-head MLP (K=2)", "DDPM 64 (K=4)", "DDIM 16 (K=4)"]
        fig, axes = plt.subplots(len(scenes), len(cols), figsize=(3.1 * len(cols), 3.1 * len(scenes)))
        for row, sc in enumerate(scenes):
            pl = plan_geometric(np.array(sc.hand_xy), np.array(sc.goal_xy), np.array(sc.obstacle_after))
            sets = [[np.asarray(pl.path_16)] if pl.success else []]
            for kind, K, smp, S in (("single", 1, "ddpm", 64), ("twohead", 2, "ddpm", 64), ("ddpm", 4, "ddpm", 64),
                                    ("ddpm", 4, "ddim", 16)):
                sets.append(list(generate_candidates(kind, models[kind], [sc], K, sampler=smp, S=S, sched=sched,
                                                     eval_seed=plan["test_eval_seed"], repeat=0, device=a.device)[0]))
            for col, paths in enumerate(sets):
                ax = axes[row, col]
                if paths:
                    res = judge_scene(sc, np.stack(paths))
                    _draw(ax, sc, paths, res, cols[col] if row == 0 else None)
                    ax.set_xlabel(f"valid {sum(res['cand_valid'])}/{len(paths)}", fontsize=8)
                if col == 0:
                    ax.set_ylabel(f"{sc.scene_id}\n({sc.scene_type})", fontsize=8)
        fig.suptitle(f"{split}: same-scene comparison, final EMA checkpoints, seed 11 "
                     "(solid = valid, dotted = rejected, thick = selected)")
        fig.tight_layout()
        fig.savefig(Path(out) / f"e4_compare_{split}.png", dpi=130)
        plt.close(fig)


def fig_e4_denoise(a, sched, plan, out):
    model = _models(a.e2, a.runs, a.device)["ddpm"]
    scenes = _pick(load_split(Path(a.data) / "id_test")[0])
    show = [63, 48, 32, 16, 8, 0]
    fig, axes = plt.subplots(len(scenes), len(show) + 1, figsize=(3.0 * (len(show) + 1), 3.1 * len(scenes)))
    for row, sc in enumerate(scenes):
        cond = torch.tensor(scene_condition(sc), dtype=torch.float32)[None].repeat(4, 1).to(a.device)
        noise = [candidate_noise(plan["test_eval_seed"], sc.scene_id, 0, k) for k in range(4)]
        z = torch.tensor(np.stack([n[0] for n in noise])).to(a.device)
        step = torch.tensor(np.stack([n[1] for n in noise], axis=1)).to(a.device)
        with torch.no_grad():
            z0, traj = sample_ddpm(model, cond, z, step, sched, return_trajectory=True)
        by_t = {s["t_idx"]: s["z0_hat"].numpy().astype(np.float64) for s in traj}
        final = np.stack([z_to_path(v, sc.hand_xy, sc.goal_xy) for v in z0.cpu().numpy().astype(np.float64)])
        res = judge_scene(sc, final)
        for col, t_idx in enumerate(show):
            ax = axes[row, col]
            paths = [z_to_path(v, sc.hand_xy, sc.goal_xy) for v in by_t[t_idx]]
            plot_scene(ax, sc, paths=paths, colors=CAND, show_nominal=False,
                       title=f"z0 estimate at t={t_idx + 1}" if row == 0 else None)
            ax.set_xlim(-0.15, 1.15)
            ax.set_ylim(-0.15, 1.15)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"{sc.scene_id}\n({sc.scene_type})", fontsize=8)
        _draw(axes[row, -1], sc, list(final), res, "final (solid = valid)" if row == 0 else None)
    fig.suptitle("Final DDPM reverse diffusion on id_test (64 steps, K=4, seed 11 checkpoint)")
    fig.tight_layout()
    fig.savefig(Path(out) / "e4_denoise.png", dpi=130)
    plt.close(fig)


FAILURES = [  # (제목, 구성 선택, 조건)
    ("no valid candidate: obstacle crossing", "ddpm100",
     lambda r: (not r["valid"]) and r["called"] and any("obstacle" in t for t in r["cand_tags"])),
    ("blocked side proposed", "ddpm100", lambda r: any("blocked_side" in t for t in r["cand_tags"])),
    ("mixed-side candidate", "ddpm100", lambda r: any("mixed_side" in t for t in r["cand_tags"])),
    ("both-side scene, one side only", "ddpm100",
     lambda r: r["scene_type"] == "both" and r["valid"] and not r["both_covered"]),
    ("single MLP: mean path into obstacle", "single",
     lambda r: r["scene_type"] == "both" and not r["valid"]),
    ("two-head MLP failure", "twohead", lambda r: not r["valid"]),
]


def fig_e4_failures(a, sched, plan, out):
    models = _models(a.e2, a.runs, a.device)
    chosen = plan["budget_mapping"]["100"]["cfg"]
    panels, notes = [], []
    for split in ("id_test", "ood_test"):
        scenes = {s.scene_id: s for s in load_split(Path(a.data) / split)[0]}
        recs = [r for r in te.read_records(Path(a.e4) / f"{split}_records.jsonl.gz") if r["seed"] == 11]
        for title, which, cond in FAILURES:
            name = chosen if which == "ddpm100" else which
            hit = next((r for r in recs if r["cfg"] == name and cond(r)), None)
            if hit is None:
                notes.append(f"{split}: no case for '{title}' ({name})")
                continue
            c = te.cfg_from_id(name)
            sc = scenes[hit["scene_id"]]
            paths = generate_candidates(c["kind"], models[c["kind"]], [sc], c["K"], sampler=c["sampler"] or "ddpm",
                                        S=c["S"] or 64, sched=sched, eval_seed=plan["test_eval_seed"],
                                        repeat=hit["repeat"], device=a.device)[0]
            res = judge_scene(sc, paths)
            if res["cand_tags"] != hit["cand_tags"]:
                raise SystemExit(f"재생성 판정이 기록과 다름: {split} {name} {sc.scene_id} r{hit['repeat']}")
            panels.append((f"{split}: {title}\n{name}, {sc.scene_id} ({sc.scene_type}), rep {hit['repeat']}", sc,
                           list(paths), res))
    n = len(panels)
    cols = 4
    rows = max(1, (n + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.7 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, sc, paths, res) in zip(axes.flat, panels):
        ax.axis("on")
        _draw(ax, sc, paths, res)
        ax.set_title(title, fontsize=7)
        tags = "; ".join(",".join(t) if t else "ok" for t in res["cand_tags"])
        ax.set_xlabel(tags, fontsize=6)
    fig.suptitle("Representative test failures (seed 11; regenerated with the recorded noise, tags match records)")
    fig.tight_layout()
    fig.savefig(Path(out) / "e4_failures.png", dpi=130)
    plt.close(fig)
    (Path(out) / "e4_failures_notes.json").write_text(json.dumps(
        {"panels": [p[0] for p in panels], "missing": notes}, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--e2", required=True)
    ap.add_argument("--e3", required=True)
    ap.add_argument("--e4", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", nargs="+")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    sched = cosine_schedule(64)
    plan = json.loads((Path(a.e3) / "frozen_plan.json").read_text())
    jobs = {"e2_curves": lambda: fig_e2_curves(a.e2, a.out), "e3_cost": lambda: fig_e3_cost(a.e3, a.out),
            "e4_budget": lambda: fig_e4_budget(a.e3, a.e4, a.out),
            "e4_compare": lambda: fig_e4_compare(a, sched, plan, a.out),
            "e4_denoise": lambda: fig_e4_denoise(a, sched, plan, a.out),
            "e4_failures": lambda: fig_e4_failures(a, sched, plan, a.out)}
    for name, fn in jobs.items():
        if a.only and name not in a.only:
            continue
        fn()
        print("fig", name, flush=True)


if __name__ == "__main__":
    main()
