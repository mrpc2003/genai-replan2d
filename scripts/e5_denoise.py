"""E5 선택 분석: 역확산 중 우회 방향과 경로 유효성이 언제 안정되는가(계획서 8.1절).

- DDPM 64단계, K = 4 고정. 동결 계획의 체크포인트와 test_eval_seed, 반복 5회를 그대로 쓴다.
- 장면: id_test·ood_test 각각 파일 순서로 양쪽 20, 위쪽만 5, 아래쪽만 5(결과와 무관한 사전 규칙).
- 후보 20개(반복 5 × 후보 4)는 모두 주 평가 후보와 같은 난수다. 최종 판정이 E4 기록과 하나라도 다르면 중단한다.
- 단계 s = 1..64는 역확산 s번째 호출(t_idx = 64 - s)에서 모델이 추정한 깨끗한 경로 x̂0다.
- 이 분석으로 테스트 설정을 바꾸지 않으며, 조기 탈락 정책의 성능을 주장하지 않는다.

사용법(서버, project/):
    python scripts/e5_denoise.py --stage run report --data ../data --runs ../runs/e2 --sel results/e2/selection.json \\
        --plan results/e3/frozen_plan.json --plan-sha <sha256> --e4 results/e4 --out results/e5 --device cuda:0
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import timed_eval as te  # noqa: E402
from e3_val import load_models  # noqa: E402
from e1_extend import signed_margin  # noqa: E402
from e4_test import load_plan  # noqa: E402
from replan2d.config import R as R_INFL  # noqa: E402
from replan2d.data import load_split, scene_condition, z_to_path  # noqa: E402
from replan2d.diffusion import cosine_schedule, sample_ddpm  # noqa: E402
from replan2d.evaluate import candidate_noise, judge_scene  # noqa: E402
from replan2d.geometry import check_path, route_side  # noqa: E402

CFG = "ddpm-ddpm64-K4"
K = 4
T = 64
PICK = (("both", 20), ("up_only", 5), ("down_only", 5))
SPLITS = ("id_test", "ood_test")
CHECK_STEPS = (8, 16, 32, 48, 56, 60)
CODE = {"up": "u", "down": "d", "mixed": "m", "none": "n"}
TAIL = 33   # 여유는 단계 33~64에서만 잰다(앞 구간은 경로 모양이 크게 흔들림)
MARGIN_STEPS = (40, 48, 56, 60, 62, 63, 64)


def pick(scenes):
    out = []
    for kind, n in PICK:
        out += [s for s in scenes if s.scene_type == kind][:n]
    return out


def side_valid(scene, path):
    chk = check_path(path, scene.obstacle_after, scene.hand_xy, scene.goal_xy)
    if "shape" in chk.reasons or "nonfinite" in chk.reasons:
        return "none", False
    return route_side(path, scene.obstacle_after), bool(chk.valid)


def stage_run(a, plan):
    seeds = [int(s) for s in plan["checkpoints"]["ddpm"]]
    models, ckpts = load_models(a.sel, a.runs, a.device, seeds)
    for s, info in plan["checkpoints"]["ddpm"].items():
        if ckpts["ddpm"][s]["sha256"] != info["sha256"]:
            raise SystemExit(f"체크포인트 해시 불일치: ddpm s{s}")
    sched = cosine_schedule(T)
    eval_seed, repeats = plan["test_eval_seed"], plan["test_repeats"]
    mismatch, n = [], 0
    with gzip.open(Path(a.out) / "e5_records.jsonl.gz", "wt", encoding="utf-8") as fh:
        for split in SPLITS:
            scenes = pick(load_split(Path(a.data) / split)[0])
            want = {s.scene_id for s in scenes}
            ref = {(r["seed"], r["repeat"], r["scene_id"]): r
                   for r in te.read_records(Path(a.e4) / f"{split}_records.jsonl.gz")
                   if r["cfg"] == CFG and r["scene_id"] in want}
            for seed in seeds:
                model = models[seed]["ddpm"]
                for rep in range(repeats):
                    for sc in scenes:
                        rec = ref[(seed, rep, sc.scene_id)]
                        if not rec["called"]:
                            raise SystemExit(f"기존 경로가 유효한 장면이 섞임: {sc.scene_id}")
                        noise = [candidate_noise(eval_seed, sc.scene_id, rep, k, T) for k in range(K)]
                        start = torch.tensor(np.stack([x[0] for x in noise]), device=a.device)
                        step = torch.tensor(np.stack([x[1] for x in noise], axis=1), device=a.device)
                        cond = torch.tensor(np.stack([scene_condition(sc)] * K), dtype=torch.float32,
                                            device=a.device)
                        with torch.no_grad():
                            z, traj = sample_ddpm(model, cond, start, step, sched, return_trajectory=True)
                        final = [z_to_path(v, sc.hand_xy, sc.goal_xy) for v in z.cpu().numpy()]
                        j = judge_scene(sc, np.array(final))
                        if (j["cand_tags"] != rec["cand_tags"] or j["cand_side"] != rec["cand_side"]
                                or bool(j["success"]) != bool(rec["valid"])):
                            mismatch.append(f"{split} s{seed} r{rep} {sc.scene_id}")
                        # traj는 t_idx = 63..0 순서 = 단계 s = 1..64
                        steps = [x["z0_hat"].numpy() for x in traj]
                        for k in range(K):
                            seq_side, seq_valid, margin = [], [], []
                            for si, zh in enumerate(steps, start=1):
                                path = z_to_path(zh[k], sc.hand_xy, sc.goal_xy)
                                sd, ok = side_valid(sc, path)
                                seq_side.append(CODE[sd])
                                seq_valid.append("1" if ok else "0")
                                if si >= TAIL:
                                    margin.append(round(signed_margin(path, sc.obstacle_after), 6)
                                                  if np.isfinite(path).all() else None)
                            out = dict(split=split, seed=seed, repeat=rep, scene_id=sc.scene_id,
                                       scene_type=sc.scene_type, feasible=sc.feasible_sides, k=k,
                                       side_seq="".join(seq_side), valid_seq="".join(seq_valid), margin_tail=margin,
                                       final_side=j["cand_side"][k], final_valid=bool(j["cand_valid"][k]),
                                       final_tags=j["cand_tags"][k])
                            fh.write(json.dumps(out, separators=(",", ":")) + "\n")
                            n += 1
    (Path(a.out) / "e5_run.json").write_text(json.dumps(
        {"n_candidates": n, "mismatch": mismatch, "eval_seed": eval_seed, "repeats": repeats,
         "seeds": seeds, "pick": PICK}, indent=1))
    print(f"[e5] candidates={n} mismatch={len(mismatch)}")
    if mismatch:
        raise SystemExit(f"E4 기록과 최종 판정 불일치 {len(mismatch)}건: {mismatch[:5]}")


def stable_from(seq, ok):
    """seq[i]가 끝까지 ok(i)를 만족하기 시작하는 최초 단계(1부터). 마지막 단계도 아니면 None."""
    s = None
    for i in range(len(seq) - 1, -1, -1):
        if ok(seq[i]):
            s = i + 1
        else:
            break
    return s


def analyse(recs):
    for r in recs:
        f = CODE.get(r["final_side"], "n")
        r["dir_stable"] = stable_from(r["side_seq"], lambda c: c == f) if f in "ud" else None
        r["first_valid"] = (r["valid_seq"].find("1") + 1) or None
        r["valid_stable"] = stable_from(r["valid_seq"], lambda c: c == "1") if r["final_valid"] else None
        opn = {CODE[x] for x in r["feasible"]}
        r["blocked_seq"] = "".join("1" if c in "ud" and c not in opn else "0" for c in r["side_seq"])
    return recs


def curve(recs, fn):
    if not recs:
        return np.full(T, np.nan)
    return np.array([np.mean([fn(r, i) for r in recs]) for i in range(T)])


def med(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.median(xs)), float(np.percentile(xs, 25)), float(np.percentile(xs, 75)), len(xs)) if xs else None


def stage_report(a):
    recs = analyse([json.loads(x) for x in gzip.open(Path(a.out) / "e5_records.jsonl.gz", "rt", encoding="utf-8")])
    run = json.loads((Path(a.out) / "e5_run.json").read_text())
    by = defaultdict(list)
    for r in recs:
        by[r["split"]].append(r)
    summ = {}
    L = ["# E5 역확산 중 방향 안정과 충돌 해소", "",
         f"DDPM 64단계 K=4, 장면 {sum(n for _, n in PICK)}개 × 2분할, 학습 시드 {run['seeds']}, 반복 {run['repeats']}회. "
         f"후보 {run['n_candidates']}개 모두 E4 주 평가와 같은 난수이며 최종 판정 불일치 {len(run['mismatch'])}건. "
         "단계 s는 역확산 s번째 호출에서 모델이 추정한 깨끗한 경로 x̂0(s = 64가 최종).", "",
         "## 단계별 요약", "",
         "| 분할 | 후보 | 최종 유효 | 방향 안정 단계 중앙값 [사분위] | 유효 안정 단계 중앙값 [사분위] | 방향이 먼저 안정 | "
         "유효 후 다시 무효 | 최종 방향 없음(혼합·분류 불가) |",
         "|---|---|---|---|---|---|---|---|"]
    for split in SPLITS:
        R = by[split]
        fv = [r for r in R if r["final_valid"]]
        d, v = med([r["dir_stable"] for r in fv]), med([r["valid_stable"] for r in fv])
        both = [r for r in fv if r["dir_stable"] is not None and r["valid_stable"] is not None]
        first = np.mean([r["dir_stable"] < r["valid_stable"] for r in both])
        reinv = np.mean([r["first_valid"] is not None and r["first_valid"] < r["valid_stable"] for r in fv])
        nodir = np.mean([r["final_side"] not in ("up", "down") for r in R])
        summ[split] = dict(n=len(R), final_valid=len(fv) / len(R), dir_stable=d, valid_stable=v,
                           dir_first=float(first), revalid=float(reinv), no_dir=float(nodir))
        fmt = lambda m: "-" if m is None else f"{m[0]:.0f} [{m[1]:.0f}, {m[2]:.0f}]"  # noqa: E731
        L.append(f"| {split} | {len(R)} | {len(fv) / len(R):.3f} | {fmt(d)} | {fmt(v)} | {first:.3f} | "
                 f"{reinv:.3f} | {nodir:.3f} |")
    L += ["", "방향·유효 안정 단계는 최종 유효 후보만 집계. '방향이 먼저 안정' = 방향 안정 단계 < 유효 안정 단계. "
          "'유효 후 다시 무효' = 한 번 유효해진 뒤 다시 무효가 되었다가 최종 유효가 된 후보.", "",
          "## 초기 고노이즈 구간의 불안정", "",
          "| 분할 | " + " | ".join(f"s={s} 혼합·분류 불가" for s in (1, 4, 8, 16)) + " | s 1~8 방향 전환 평균 | s 9~64 방향 전환 평균 |",
          "|---|" + "---|" * 6]
    for split in SPLITS:
        R = by[split]
        cells = [f"{np.mean([r['side_seq'][s - 1] in 'mn' for r in R]):.3f}" for s in (1, 4, 8, 16)]
        flips = lambda seq: sum(x != y for x, y in zip(seq[:-1], seq[1:]))  # noqa: E731
        early = np.mean([flips(r["side_seq"][:8]) for r in R])
        late = np.mean([flips(r["side_seq"][8:]) for r in R])
        L.append(f"| {split} | " + " | ".join(cells) + f" | {early:.2f} | {late:.2f} |")
    L += ["", "## 중간 검사로 최종 실패를 알 수 있는가", "",
          "중간 단계 s에서 x̂0가 무효인 후보를 '탈락 후보'로 본다. 정밀도 = 탈락 후보 중 실제 최종 무효 비율, "
          "재현율 = 최종 무효 후보 중 s에서 이미 무효였던 비율, 오탈락 = 최종 유효 후보 중 s에서 무효였던 비율.", "",
          "| 분할 | s | 탈락 후보 비율 | 정밀도 | 재현율 | 오탈락 |", "|---|---|---|---|---|---|"]
    pred = {}
    for split in SPLITS:
        R = by[split]
        bad = np.array([not r["final_valid"] for r in R])
        for s in CHECK_STEPS:
            flag = np.array([r["valid_seq"][s - 1] == "0" for r in R])
            prec = bad[flag].mean() if flag.any() else float("nan")
            rec_ = flag[bad].mean() if bad.any() else float("nan")
            fa = flag[~bad].mean()
            pred[f"{split}|{s}"] = dict(flag=float(flag.mean()), precision=float(prec), recall=float(rec_),
                                        false_drop=float(fa))
            L.append(f"| {split} | {s} | {flag.mean():.3f} | {prec:.3f} | {rec_:.3f} | {fa:.3f} |")
    L += ["", "한쪽만 열린 장면에서 막힌 방향을 쓰는 x̂0 비율(최종 결과별).", "",
          "| 분할 | 최종 결과 | 후보 | " + " | ".join(f"s={s}" for s in (1, 8, 16, 32, 64)) + " |",
          "|---|---|---|" + "---|" * 5]
    for split in SPLITS:
        one = [r for r in by[split] if r["scene_type"] != "both"]
        groups = (("최종 막힌 방향", [r for r in one if "blocked_side" in r["final_tags"]]),
                  ("최종 열린 방향·유효", [r for r in one if r["final_valid"]]),
                  ("최종 열린 방향·무효", [r for r in one if not r["final_valid"] and "blocked_side" not in r["final_tags"]]))
        for name, G in groups:
            cells = [f"{np.mean([r['blocked_seq'][s - 1] == '1' for r in G]):.3f}" if G else "-" for s in (1, 8, 16, 32, 64)]
            L.append(f"| {split} | {name} | {len(G)} | " + " | ".join(cells) + " |")
    L += ["", "## 마지막 단계에서 장애물 여유 변화", "",
          f"부호 있는 여유(작업 영역 단위)의 중앙값. 0 미만이면 팽창 장애물 안, -{R_INFL:g} 미만이면 실제 장애물 안. "
          "'최종 무효·장애물'은 최종 실패 태그에 obstacle이 있는 후보.", "",
          "| 분할 | 최종 결과 | 후보 | " + " | ".join(f"s={s}" for s in MARGIN_STEPS) + " | s=60에서 유효였던 비율 |",
          "|---|---|---|" + "---|" * (len(MARGIN_STEPS) + 1)]
    margin = {}
    for split in SPLITS:
        R_ = by[split]
        for name, G in (("최종 유효", [r for r in R_ if r["final_valid"]]),
                        ("최종 무효·장애물", [r for r in R_ if not r["final_valid"] and "obstacle" in r["final_tags"]]),
                        ("최종 무효·기타", [r for r in R_ if not r["final_valid"] and "obstacle" not in r["final_tags"]])):
            meds = []
            for st_ in MARGIN_STEPS:
                xs = [r["margin_tail"][st_ - TAIL] for r in G if r["margin_tail"][st_ - TAIL] is not None]
                meds.append(float(np.median(xs)) if xs else None)
            v60 = np.mean([r["valid_seq"][59] == "1" for r in G]) if G else float("nan")
            margin[f"{split}|{name}"] = dict(n=len(G), median=meds, valid_at_60=float(v60))
            L.append(f"| {split} | {name} | {len(G)} | " + " | ".join("-" if m is None else f"{m:+.4f}" for m in meds)
                     + f" | {v60:.3f} |")
    (Path(a.out) / "e5_tables.md").write_text("\n".join(L) + "\n")
    (Path(a.out) / "e5_summary.json").write_text(json.dumps({"summary": summ, "predict": pred, "margin": margin}, indent=1))
    print("\n".join(L))

    # 그림
    s_ax = np.arange(1, T + 1)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
    st = {"id_test": "-", "ood_test": "--"}
    for split in SPLITS:
        R = by[split]
        fin = {id(r): CODE.get(r["final_side"], "n") for r in R}
        ax[0, 0].plot(s_ax, curve([r for r in R if fin[id(r)] in "ud"],
                                  lambda r, i: r["side_seq"][i] == CODE[r["final_side"]]),
                      st[split], color="tab:blue", label=f"{split}: same side as final")
        ax[0, 0].plot(s_ax, curve(R, lambda r, i: r["side_seq"][i] in "mn"), st[split], color="tab:gray",
                      label=f"{split}: mixed / unclassifiable")
        fv = [r for r in R if r["final_valid"]]
        fi = [r for r in R if not r["final_valid"]]
        ax[0, 1].plot(s_ax, curve(fv, lambda r, i: r["valid_seq"][i] == "1"), st[split], color="tab:green",
                      label=f"{split}: finally valid (n={len(fv)})")
        ax[0, 1].plot(s_ax, curve(fi, lambda r, i: r["valid_seq"][i] == "1"), st[split], color="tab:red",
                      label=f"{split}: finally invalid (n={len(fi)})")
        for key, col in (("dir_stable", "tab:blue"), ("valid_stable", "tab:green")):
            xs = np.sort([r[key] for r in fv if r[key] is not None])
            ax[1, 0].step(xs, np.arange(1, len(xs) + 1) / len(fv), st[split], color=col, where="post",
                          label=f"{split}: {'side fixed' if key == 'dir_stable' else 'stays valid'}")
        tail = np.arange(TAIL, T + 1)
        for name, G, col in (("finally valid", fv, "tab:green"),
                             ("finally invalid (obstacle)", [r for r in fi if "obstacle" in r["final_tags"]], "tab:red")):
            m = np.array([[np.nan if x is None else x for x in r["margin_tail"]] for r in G])
            ax[1, 1].plot(tail, np.nanmedian(m, axis=0), st[split], color=col, label=f"{split}: {name} (n={len(G)})")
            if split == "id_test":
                ax[1, 1].fill_between(tail, np.nanpercentile(m, 25, axis=0), np.nanpercentile(m, 75, axis=0),
                                      color=col, alpha=0.12, linewidth=0)
    titles = ("(a) side of the clean-path estimate vs final side", "(b) clean-path estimate passes the checker",
              "(c) step from which side / validity no longer changes\n(finally valid candidates, cumulative)",
              "(d) obstacle clearance of the estimate in the last 32 steps\n(median; band = ID quartiles)")
    ylabels = ("fraction of candidates", "fraction valid", "cumulative fraction", "signed clearance (0 = inflated edge)")
    for axx, ttl, yl in zip(ax.flat, titles, ylabels):
        axx.set(title=ttl, xlabel="reverse step s (1 = noisiest, 64 = final)", ylabel=yl, xlim=(1, 64), ylim=(-0.02, 1.02))
        axx.grid(alpha=0.3)
    ax[1, 1].set(xlim=(TAIL, 64), ylim=(-0.03, 0.03))
    ax[1, 1].axhline(0, color="k", linewidth=0.8)
    ax[1, 1].axhline(-R_INFL, color="k", linewidth=0.8, linestyle=":")
    ax[1, 1].text(TAIL + 0.5, -R_INFL + 0.001, "real obstacle edge", fontsize=7.5)
    for axx in ax.flat:
        axx.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(Path(a.out) / "e5_steps.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", choices=["run", "report"], required=True)
    ap.add_argument("--data")
    ap.add_argument("--runs")
    ap.add_argument("--sel")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--plan-sha", required=True)
    ap.add_argument("--e4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    plan = load_plan(a)
    if "run" in a.stage:
        stage_run(a, plan)
    if "report" in a.stage:
        stage_report(a)


if __name__ == "__main__":
    main()
