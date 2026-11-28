"""E1 결과(JSON)에서 그림과 표를 만든다.

사용법(서버):
    python scripts/e1_figs.py --results results/e1 --runs ../runs/e1 --data ../data --device cuda:0

그림 글자는 영어로 쓴다(서버에 한글 글꼴이 없다). 표는 results/e1/e1_tables.md에 쓴다.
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

from exp_common import ROOT  # noqa: E402,F401  (sys.path 설정)
from replan2d.data import load_split, scene_condition, z_to_path  # noqa: E402
from replan2d.diffusion import cosine_schedule, sample_ddpm  # noqa: E402
from replan2d.evaluate import candidate_noise, generate_candidates, judge_scene  # noqa: E402
from replan2d.planner import plan_geometric  # noqa: E402
from replan2d.train import load_checkpoint  # noqa: E402
from replan2d.viz import plot_scene  # noqa: E402

COLORS = {"ddpm": "tab:blue", "single": "tab:orange", "twohead": "tab:green"}
NAMES = {"ddpm": "DDPM (64 steps)", "single": "single MLP", "twohead": "two-head MLP"}
CAND_COLORS = ["tab:blue", "tab:red", "tab:purple", "tab:olive"]


def _load(results, name):
    path = Path(results) / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _smooth(log, width=10):
    """손실 기록을 width개씩 이동 평균한다(그림용)."""
    upd = np.array([r["update"] for r in log])
    loss = np.array([r["loss"] for r in log])
    if len(loss) < width:
        return upd, loss
    kernel = np.ones(width) / width
    return upd[width - 1:], np.convolve(loss, kernel, mode="valid")


def fig_overfit(over, out):
    """8장면 과적합: 학습 손실과, 같은 8장면에서 순수 노이즈로 생성한 결과."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for kind, item in over["models"].items():
        upd, loss = _smooth(item["train_log"])
        axes[0].plot(upd, loss, color=COLORS[kind], label=NAMES[kind])
        cu = [c["update"] for c in item["curve"]]
        axes[1].plot(cu, [c["pure"]["success_rate"] for c in item["curve"]], color=COLORS[kind],
                     label=f"{NAMES[kind]} (K={item['K']})")
        axes[2].plot(cu, [c["pure"]["candidate_valid_rate"] for c in item["curve"]],
                     color=COLORS[kind], label=NAMES[kind])
    axes[0].set_yscale("log")
    axes[0].set_title("training loss (each model's own loss)")
    axes[1].set_title("scene success, generated from pure noise")
    axes[2].set_title("fraction of valid candidates")
    for ax in axes:
        ax.set_xlabel("update")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[1:]:
        ax.set_ylim(-0.02, 1.02)
    fig.suptitle(f"E1 overfit check: {len(over['scene_ids'])} scenes, 32 demos (train = eval scenes)")
    fig.tight_layout()
    fig.savefig(Path(out) / "e1_overfit.png", dpi=140)
    plt.close(fig)


def fig_pilot(pilot, out):
    """파일럿 200장면: 손실 곡선과 체크포인트별 생성 결과(학습 장면, 검증 장면)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    base = pilot["baselines_val"]
    for col, kind in enumerate(("ddpm", "single", "twohead")):
        item = pilot["models"][kind]
        ax = axes[0, col]
        upd, loss = _smooth(item["train_log"])
        ax.plot(upd, loss, color=COLORS[kind], label="train (moving avg)")
        ax.plot([r["update"] for r in item["val_log"]], [r["loss"] for r in item["val_log"]],
                color="black", linestyle="--", label="pilot_val")
        ax.set_yscale("log")
        ax.set_title(f"{NAMES[kind]}: loss")
        ax = axes[1, col]
        cu = [c["update"] for c in item["curve"]]
        ax.plot(cu, [c["val"]["success_rate"] for c in item["curve"]], color=COLORS[kind],
                label=f"val success (K={item['K']})")
        ax.plot(cu, [c["train"]["success_rate"] for c in item["curve"]], color=COLORS[kind],
                linestyle=":", label="train success")
        ax.plot(cu, [c["val"]["candidate_valid_rate"] for c in item["curve"]], color="gray",
                label="val candidate valid")
        ax.axhline(base["planner_success_rate"], color="black", linewidth=0.8, linestyle="--",
                   label="geometric planner")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"{NAMES[kind]}: generation on scenes")
    for ax in axes.ravel():
        ax.set_xlabel("update")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"E1 pilot: {pilot['n_train_scenes']} train scenes, {pilot['n_val_scenes']} "
                 "pilot_val scenes")
    fig.tight_layout()
    fig.savefig(Path(out) / "e1_pilot.png", dpi=140)
    plt.close(fig)


def fig_diag(over, pilot, out):
    """DDPM 진단: 확산 단계별 노이즈 예측 손실과, 노이즈를 넣은 시범의 복원."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    t = np.arange(1, 65)
    axes[0].plot(t, over["models"]["ddpm"]["loss_by_t"], color="tab:red",
                 label=f"overfit @{over['updates']} (train scenes)")
    for upd, vals in pilot["models"]["ddpm"]["loss_by_t"].items():
        axes[0].plot(t, vals, label=f"pilot @{upd} (pilot_val)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("diffusion step t (1 = almost clean, 64 = almost pure noise)")
    axes[0].set_title("noise-prediction MSE per diffusion step")

    series = [(f"overfit @{over['updates']}", over["models"]["ddpm"]["restore"], "tab:red")]
    for (upd, rows), color in zip(pilot["models"]["ddpm"]["restore"].items(), ("tab:blue", "tab:cyan")):
        series.append((f"pilot @{upd}", rows, color))
    for label, rows, color in series:
        tt = [r["t"] for r in rows]
        axes[1].plot(tt, [r["valid_rate"] for r in rows], marker="o", color=color, label=f"{label}: valid")
        axes[1].plot(tt, [r["same_side_rate"] for r in rows], marker="x", linestyle=":", color=color,
                     label=f"{label}: same side")
        axes[2].plot(tt, [r["rmse_mean"] for r in rows], marker="o", color=color, label=label)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_xlabel("noise level t added to a demo, then denoised from t")
    axes[1].set_title("restoring a noised demo (uses the answer)")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("noise level t")
    axes[2].set_title("RMSE to the original demo (workspace units)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / "e1_ddpm_diag.png", dpi=140)
    plt.close(fig)


def fig_preview(preview, out):
    """추론 구성 12개의 pilot_val 성공률과 후보 유효율(구성 선택용이 아닌 미리 보기)."""
    cks = list(preview["checkpoints"].items())
    fig, axes = plt.subplots(len(cks), 2, figsize=(10, 3.6 * len(cks)), squeeze=False)
    for row, (upd, rows) in enumerate(cks):
        labels = []
        for r in rows:
            name = f"{r['sampler'].upper()} {r['S']}"
            if name not in labels:
                labels.append(name)
        for col, (key, title) in enumerate((("success_rate", "scene success"),
                                            ("candidate_valid_rate", "candidate valid"))):
            grid = np.zeros((len(labels), 3))
            for r in rows:
                grid[labels.index(f"{r['sampler'].upper()} {r['S']}"), (1, 2, 4).index(r["K"])] = r[key]
            ax = axes[row, col]
            im = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(3), ["K=1", "K=2", "K=4"])
            ax.set_yticks(range(len(labels)), labels)
            for i in range(grid.shape[0]):
                for j in range(3):
                    ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                            color="white" if grid[i, j] < 0.6 else "black")
            ax.set_title(f"{title}, pilot ckpt @{upd}")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(Path(out) / "e1_preview.png", dpi=140)
    plt.close(fig)


def _pick_scenes(scenes):
    """그림에 쓸 장면: 양쪽 2개, 위쪽만 1개, 아래쪽만 1개(파일 순서에서 처음 나오는 것)."""
    picked, want = [], {"both": 2, "up_only": 1, "down_only": 1}
    for s in scenes:
        if want.get(s.scene_type, 0) > 0:
            picked.append(s)
            want[s.scene_type] -= 1
    return picked


def fig_denoise(args, sched, out, update):
    """역확산 과정: 순수 노이즈에서 시작한 후보 4개의 깨끗한 경로 추정치가 단계마다 변하는 모습."""
    scenes = _pick_scenes(load_split(Path(args.data) / "pilot_val")[0])
    model, _ = load_checkpoint(Path(args.runs) / "pilot" / "ddpm" / f"ckpt_{update:06d}.pt", args.device)
    show = [63, 48, 32, 16, 8, 0]
    fig, axes = plt.subplots(len(scenes), len(show) + 1, figsize=(3.0 * (len(show) + 1), 3.1 * len(scenes)))
    for row, sc in enumerate(scenes):
        cond = torch.tensor(scene_condition(sc), dtype=torch.float32)[None].repeat(4, 1).to(args.device)
        noise = [candidate_noise(0, sc.scene_id, 0, k) for k in range(4)]
        z = torch.tensor(np.stack([n[0] for n in noise])).to(args.device)
        step = torch.tensor(np.stack([n[1] for n in noise], axis=1)).to(args.device)   # (T, 4, 28)
        z0, traj = sample_ddpm(model, cond, z, step, sched, return_trajectory=True)
        by_t = {s["t_idx"]: s["z0_hat"].numpy().astype(np.float64) for s in traj}
        final = [z_to_path(v, sc.hand_xy, sc.goal_xy) for v in z0.cpu().numpy().astype(np.float64)]
        res = judge_scene(sc, np.stack(final))
        for col, t_idx in enumerate(show):
            ax = axes[row, col]
            paths = [z_to_path(v, sc.hand_xy, sc.goal_xy) for v in by_t[t_idx]]
            plot_scene(ax, sc, paths=paths, colors=CAND_COLORS, show_nominal=False,
                       title=f"z0 estimate at t={t_idx + 1}" if row == 0 else None)
            ax.set_xlim(-0.15, 1.15)
            ax.set_ylim(-0.15, 1.15)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"{sc.scene_id}\n({sc.scene_type})", fontsize=8)
        ax = axes[row, -1]
        plot_scene(ax, sc, show_nominal=True, title="final (solid = valid)" if row == 0 else None)
        for k, p in enumerate(final):
            ax.plot(p[:, 0], p[:, 1], marker=".", color=CAND_COLORS[k],
                    linestyle="-" if res["cand_valid"][k] else ":", linewidth=1.8 if res["selected"] == k else 1.0)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"E1 reverse diffusion (DDPM 64 steps, K=4, pilot ckpt @{update}, pilot_val scenes)")
    fig.tight_layout()
    fig.savefig(Path(out) / "e1_denoise.png", dpi=140)
    plt.close(fig)


def fig_compare(args, sched, out, update):
    """같은 장면에서 방법별 출력 비교: 기하 계획기, 단일 MLP, 두 후보 MLP, DDPM K=4."""
    scenes = _pick_scenes(load_split(Path(args.data) / "pilot_val")[0])
    models = {k: load_checkpoint(Path(args.runs) / "pilot" / k / f"ckpt_{update:06d}.pt", args.device)[0]
              for k in ("single", "twohead", "ddpm")}
    cols = ["geometric planner", "single MLP (K=1)", "two-head MLP (K=2)", "DDPM 64 (K=4)"]
    fig, axes = plt.subplots(len(scenes), 4, figsize=(13, 3.2 * len(scenes)))
    for row, sc in enumerate(scenes):
        plan = plan_geometric(np.array(sc.hand_xy), np.array(sc.goal_xy), np.array(sc.obstacle_after))
        sets = [[np.asarray(plan.path_16)] if plan.success else []]
        for kind, K in (("single", 1), ("twohead", 2), ("ddpm", 4)):
            sets.append(list(generate_candidates(kind, models[kind], [sc], K, sampler="ddpm", S=64,
                                                 sched=sched, eval_seed=0, repeat=0, device=args.device)[0]))
        for col, paths in enumerate(sets):
            ax = axes[row, col]
            plot_scene(ax, sc, show_nominal=True, title=cols[col] if row == 0 else None)
            if paths:
                res = judge_scene(sc, np.stack(paths))
                for k, p in enumerate(paths):
                    ax.plot(p[:, 0], p[:, 1], marker=".", color=CAND_COLORS[k],
                            linestyle="-" if res["cand_valid"][k] else ":")
                ax.set_xlabel(f"valid {sum(res['cand_valid'])}/{len(paths)}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"{sc.scene_id}\n({sc.scene_type})", fontsize=8)
    fig.suptitle(f"E1 same-scene comparison (pilot ckpt @{update}; dotted = rejected by the checker)")
    fig.tight_layout()
    fig.savefig(Path(out) / "e1_compare.png", dpi=140)
    plt.close(fig)


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def write_tables(over, pilot, preview, timing, out):
    """기록에 붙일 표를 JSON에서 만든다(손으로 옮겨 적지 않기 위해)."""
    L = []
    if over:
        L += ["## 과적합 점검 (8장면, 학습 장면에서 생성)", "",
              "| 모델 | K | 갱신 | 학습 손실 | 장면 성공률 | 후보 유효율 | 두 방향 확보(양쪽 장면) | 실패 태그(후보 수) |",
              "|---|---|---|---|---|---|---|---|"]
        for kind, item in over["models"].items():
            for c in item["curve"]:
                if c["update"] not in (500, 1000, 2000, 5000, 10000, over["updates"]):
                    continue
                loss = [r["loss"] for r in item["train_log"] if r["update"] == c["update"]]
                p = c["pure"]
                L.append(f"| {kind} | {item['K']} | {c['update']} | {_f(loss[0], 5) if loss else '-'} | "
                         f"{_f(p['success_rate'])} | {_f(p['candidate_valid_rate'])} | "
                         f"{_f(p['both_sides_covered_rate'])} | {p['tag_counts']} / {p['n_candidates']} |")
        L += ["", "### 노이즈를 넣은 시범의 복원 (과적합 모델, 정답 사용)", "",
              "| t | 유효율 | 같은 쪽으로 복원 | 원래 시범과의 RMSE |", "|---|---|---|---|"]
        for r in over["models"]["ddpm"]["restore"]:
            L.append(f"| {r['t']} | {_f(r['valid_rate'])} | {_f(r['same_side_rate'])} | {_f(r['rmse_mean'], 4)} |")
    if pilot:
        b = pilot["baselines_val"]
        L += ["", "## 파일럿 (학습 200장면, pilot_val 100장면)", "",
              f"학습 없는 기준(pilot_val): 재계획 없음 {_f(b['no_replan_success_rate'])}, "
              f"기하 계획기 {_f(b['planner_success_rate'])} (평균 길이 {_f(b['planner_length_mean'], 4)})", "",
              "| 모델 | K | 갱신 | 검증 손실 | val 성공률 | val 후보 유효율 | 학습 장면 성공률 | 길이 비(선택 경로/계획기) | "
              "val 유형별 성공률 |", "|---|---|---|---|---|---|---|---|---|"]
        for kind, item in pilot["models"].items():
            vl = {r["update"]: r["loss"] for r in item["val_log"]}
            for c in item["curve"]:
                if c["update"] not in (500, 1000, 2000, 5000, 10000, 15000, pilot["updates"]):
                    continue
                v = c["val"]
                L.append(f"| {kind} | {item['K']} | {c['update']} | {_f(vl.get(c['update']), 5)} | "
                         f"{_f(v['success_rate'])} | {_f(v['candidate_valid_rate'])} | "
                         f"{_f(c['train']['success_rate'])} | {_f(v['length_ratio_mean'], 4)} | "
                         f"{ {k: round(x, 3) for k, x in v['success_by_type'].items()} } |")
        L += ["", "| 모델 | 파라미터 수 | 학습 시간(초) | 장치 |", "|---|---|---|---|"]
        for kind, item in pilot["models"].items():
            s = item["summary"]
            num = s.get("parameter_count", s.get("n_params", s.get("parameters")))
            sec = s.get("train_seconds", s.get("seconds", s.get("training_seconds")))
            L.append(f"| {kind} | {num} | {_f(sec, 1)} | {s.get('device', '-')} |")
    if preview:
        for upd, rows in preview["checkpoints"].items():
            L += ["", f"## 추론 구성 미리 보기 (pilot_val, 파일럿 체크포인트 {upd}, 3회 반복 평균)", "",
                  "| 샘플러 | S | K | 성공률 | 후보 유효율 | 두 방향 확보 | 같은 방향 반복 | 길이 비 |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in rows:
                L.append(f"| {r['sampler']} | {r['S']} | {r['K']} | {_f(r['success_rate'])} | "
                         f"{_f(r['candidate_valid_rate'])} | {_f(r['both_sides_covered_rate'])} | "
                         f"{_f(r['same_side_repeat_rate'])} | {_f(r['length_ratio_mean'], 4)} |")
    if timing:
        p = timing["planner_cpu"]
        L += ["", f"## 단일 장면 지연 추정 (파일럿 앞 {timing['n_scenes']}장면, 정식 측정 아님)", "",
              f"기하 계획기(CPU): p50 {_f(p['p50_ms'])} ms, p95 {_f(p['p95_ms'])} ms", "",
              "| 장치 | 모델 | 샘플러 | S | K | p50 (ms) | p95 (ms) |", "|---|---|---|---|---|---|---|"]
        for dev, block in timing["devices"].items():
            for r in block["rows"]:
                L.append(f"| {dev} | {r['kind']} | {r['sampler'] or '-'} | {r['S'] or '-'} | {r['K']} | "
                         f"{_f(r['p50_ms'])} | {_f(r['p95_ms'])} |")
    (Path(out) / "e1_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    """results/e1의 JSON을 읽어 그림과 표를 쓴다. 체크포인트가 있으면 역확산·비교 그림도 만든다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--runs", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--update", type=int, default=20000)
    args = parser.parse_args()
    out = Path(args.results)
    over, pilot = _load(out, "overfit"), _load(out, "pilot")
    preview, timing = _load(out, "preview"), _load(out, "timing")
    if over:
        fig_overfit(over, out)
    if pilot:
        fig_pilot(pilot, out)
    if over and pilot:
        fig_diag(over, pilot, out)
    if preview:
        fig_preview(preview, out)
    write_tables(over, pilot, preview, timing, out)
    if args.runs and args.data:
        sched = cosine_schedule(64)
        fig_denoise(args, sched, out, args.update)
        fig_compare(args, sched, out, args.update)
    print("wrote", sorted(p.name for p in out.glob("e1_*")))


if __name__ == "__main__":
    main()
