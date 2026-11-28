"""E4: 동결한 구성으로 ID·OOD 테스트를 한 번 실행하고 결과를 집계한다.

전제: results/e3/frozen_plan.json이 테스트 전에 만들어지고 그 sha256이 기록되어 있어야 한다.
      --plan-sha로 받은 값과 파일 해시가 다르거나, 체크포인트 해시가 동결 기록과 다르면 실행하지 않는다.
단계(--stage)
  test   : id_test·ood_test × 동결 구성 × 학습 시드 3개 × 반복 5회(기하 계획기는 반복만). 장면 하나씩 호출.
  report : 기한 내 성공률(시드 평균·범위, 군집 bootstrap 95% 구간), 대응 차이, 장면 유형·폭 구간별 결과,
           실패 분류, ID→OOD 변화, 테스트 분할의 난도 분포(최소 통로 여유, 계획기 경로 길이).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import torch

import timed_eval as te
from e3_val import load_models, sha256  # noqa: E402
from exp_common import env_info, git_rev  # noqa: E402
from replan2d.data import load_split  # noqa: E402
from replan2d.diffusion import cosine_schedule  # noqa: E402
from replan2d.planner import plan_geometric  # noqa: E402

SPLITS = ("id_test", "ood_test")


def load_plan(a):
    path = Path(a.plan)
    got = sha256(path)
    if got != a.plan_sha:
        raise SystemExit(f"동결 계획 해시 불일치: {got} != {a.plan_sha}")
    return json.loads(path.read_text())


def stage_test(a, plan):
    seeds = [int(s) for s in plan["checkpoints"]["ddpm"]]
    models, ckpts = load_models(a.sel, a.runs, a.device, seeds)
    for kind, by in plan["checkpoints"].items():
        for s, info in by.items():
            if ckpts[kind][s]["sha256"] != info["sha256"]:
                raise SystemExit(f"체크포인트 해시 불일치: {kind} s{s}")
    sched = cosine_schedule(64)
    cfgs = [te.cfg_from_id(n) for n in plan["test_cfgs"]]
    env = {"plan_sha256": a.plan_sha, "code_rev": git_rev(), "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "before": te.gpu_snapshot(), "env": env_info(a.device), "torch_threads": torch.get_num_threads()}
    for split in SPLITS:
        scenes = load_split(Path(a.data) / split)[0][:a.limit]
        t0 = time.perf_counter()
        n = te.run_timed(cfgs, scenes, models, sched, repeats=plan["test_repeats"],
                         eval_seed=plan["test_eval_seed"], device=a.device,
                         out_path=Path(a.out) / f"{split}_records.jsonl.gz")
        env[split] = {"n_records": n, "seconds": time.perf_counter() - t0, "n_scenes": len(scenes)}
    env["after"] = te.gpu_snapshot()
    (Path(a.out) / "test_env.json").write_text(json.dumps(env, ensure_ascii=False, indent=1))


def difficulty(scenes):
    gap = np.array([s.min_corridor_gap for s in scenes])
    lens = []
    for s in scenes:
        r = plan_geometric(np.asarray(s.hand_xy), np.asarray(s.goal_xy), np.asarray(s.obstacle_after))
        if r.success:
            lens.append(r.length)
    w = np.array([s.obstacle_after[2] - s.obstacle_after[0] for s in scenes])
    q = lambda v: [float(x) for x in np.percentile(v, [5, 50, 95])]
    regimes = {}
    for s in scenes:
        regimes[s.width_regime] = regimes.get(s.width_regime, 0) + 1
    types = {}
    for s in scenes:
        types[s.scene_type] = types.get(s.scene_type, 0) + 1
    return dict(n=len(scenes), types=types, width_regimes=regimes, width_q=q(w), min_gap_q=q(gap),
                planner_len_q=q(np.array(lens)), planner_success=len(lens) / len(scenes))


def stage_report(a, plan):
    f, fs = te.fmt, te.fmt_seed
    budgets = [str(int(b)) for b in plan["budgets_ms"]]
    mapping = plan["budget_mapping"]
    res, L = {}, ["# E4 ID·OOD 최종 테스트", ""]
    env = json.loads((Path(a.out) / "test_env.json").read_text())
    L += [f"동결 계획 sha256 `{plan_sha_short(a.plan_sha)}`, 코드 `{env['code_rev']}`, 측정 장비 "
          f"{te.gpu_name(env, a.device)}, {te.gpu_note(env)}. "
          f"구성별 학습 시드 3개 × 반복 {plan['test_repeats']}회(기하 계획기는 반복만). 성공 = 예산 안에 공통 검사기를 "
          "통과한 경로를 반환. 괄호는 학습 시드 최소~최대, 대괄호는 parent_scene_id 군집 bootstrap 95% 구간.", ""]
    for split in SPLITS:
        scenes = load_split(Path(a.data) / split)[0][:a.limit]
        ids, types = [s.scene_id for s in scenes], [s.scene_type for s in scenes]
        meta = [{"parent": s.parent_scene_id, "scene_type": s.scene_type} for s in scenes]
        W = te.bootstrap_weights(meta, **plan["bootstrap"])
        idx = te.index_records(te.read_records(Path(a.out) / f"{split}_records.jsonl.gz"))
        summ = {n: te.summarize_cfg(idx[n], ids, types) for n in plan["test_cfgs"]}
        scores = {n: {B: te.scene_scores(idx[n], ids, lambda r, B=float(B): float(te.outcome(r, B) == "success"))[0]
                      for B in budgets} for n in plan["test_cfgs"]}
        ci = {n: {B: te.boot_ci(W, scores[n][B]) for B in budgets} for n in plan["test_cfgs"]}
        res[split] = dict(summary=summ, ci=ci, difficulty=difficulty(scenes))
        d = res[split]["difficulty"]
        L += [f"## {split}", "",
              f"{d['n']}장면, 유형 {d['types']}, 폭 구간 {d['width_regimes']}. 장애물 폭 5/50/95% "
              f"{', '.join(f(x) for x in d['width_q'])}, 최소 통로 여유 {', '.join(f(x) for x in d['min_gap_q'])}, "
              f"계획기 경로 길이 {', '.join(f(x) for x in d['planner_len_q'])}.", "",
              "### 기한 내 성공률", "", "| 구성 | " + " | ".join(f"{B} ms" for B in budgets) +
              " | 후보 유효율 | 양쪽 장면 두 방향 확보 | 지연 p50 / p95 (ms) |",
              "|---|" + "---|" * (len(budgets) + 3)]
        for n in plan["test_cfgs"]:
            s = summ[n]
            cells = [f"{fs(s[f'success_{B}'])} [{f(ci[n][B][1])}, {f(ci[n][B][2])}]" for B in budgets]
            L.append(f"| {n} | " + " | ".join(cells) + f" | {fs(s['cand_valid'])} | {te.cover_cell(n, s)} | "
                     f"{f(s['latency_ms']['p50'], 2)} / {f(s['latency_ms']['p95'], 2)} |")
        L += ["", "### 학습 시드별 기한 내 성공률", "", "| 구성 | 학습 시드 | " + " | ".join(f"{B} ms" for B in budgets) + " |",
              "|---|---|" + "---|" * len(budgets)]
        for n in plan["test_cfgs"]:
            for k, sd in enumerate(summ[n]["seeds"]):
                L.append(f"| {n} | {sd if sd else '-'} | " +
                         " | ".join(f(summ[n][f'success_{B}']['by_seed'][k]) for B in budgets) + " |")
        L += ["", "### 예산별 동결 구성과 기준선의 대응 차이(동결 구성 − 비교 대상)", "",
              "| 예산 | 동결 구성 | 비교 대상 | 성공률 차이 [95% 구간] |", "|---|---|---|---|"]
        res[split]["paired"] = {}
        for B in budgets:
            chosen = mapping[B]["cfg"]
            for other in plan["test_cfgs"]:
                if other == chosen or other.startswith("ddpm"):
                    continue
                diff = scores[chosen][B] - scores[other][B]
                p, lo, hi = te.boot_ci(W, diff)
                res[split]["paired"][f"{B}|{chosen}|{other}"] = (p, lo, hi)
                L.append(f"| {B} ms | {chosen} | {other} | {f(p)} [{f(lo)}, {f(hi)}] |")
        L += ["", "### 장면 유형별 100 ms 성공률과 후보 유효율", "",
              "| 구성 | 양쪽 성공 | 위쪽만 성공 | 아래쪽만 성공 | 양쪽 후보 유효 | 위쪽만 후보 유효 | 아래쪽만 후보 유효 | 양쪽 장면 유효 방향 수 |",
              "|---|---|---|---|---|---|---|---|"]
        for n in plan["test_cfgs"]:
            s = summ[n]
            b, c = s["success_100_by_type"], s["cand_valid_by_type"]
            L.append(f"| {n} | {f(b.get('both'))} | {f(b.get('up_only'))} | {f(b.get('down_only'))} | "
                     f"{f(c.get('both'))} | {f(c.get('up_only'))} | {f(c.get('down_only'))} | "
                     f"{s['valid_side_counts_both']} |")
        regimes = sorted({s.width_regime for s in scenes})
        if len(regimes) > 1:
            L += ["", "### 폭 구간별 100 ms 성공률", "", "| 구성 | " + " | ".join(regimes) + " |",
                  "|---|" + "---|" * len(regimes)]
            rmap = {s.scene_id: s.width_regime for s in scenes}
            for n in plan["test_cfgs"]:
                sc = scores[n]["100"]
                cells = [f(float(np.nanmean([v for sid, v in zip(ids, sc) if rmap[sid] == g]))) for g in regimes]
                L.append(f"| {n} | " + " | ".join(cells) + " |")
        L += ["", "### 실패 분류(호출 대비)와 후보 실패 태그(후보 대비)", "",
              "| 구성 | 예산 | 성공 | 시간 초과 | 무유효후보 | 수치 오류 | 장애물 교차 | 테이블 이탈 | 막힌 방향 | 혼합 방향 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for n in plan["test_cfgs"]:
            t = summ[n]["cand_tag_rate"]
            for B in budgets:
                o = summ[n][f"outcome_{B}"]
                L.append(f"| {n} | {B} ms | {f(o['success'])} | {f(o['timeout'])} | {f(o['no_valid'])} | "
                         f"{f(o['numerical'])} | {f(t['obstacle'])} | {f(t['table'])} | {f(t['blocked_side'])} | "
                         f"{f(t['mixed_side'])} |")
        L.append("")
    L += ["## ID → OOD 변화(100 ms 성공률, 시드 평균)", "", "| 구성 | ID | OOD | 차이 |", "|---|---|---|---|"]
    for n in plan["test_cfgs"]:
        i = res["id_test"]["summary"][n]["success_100"]["mean"]
        o = res["ood_test"]["summary"][n]["success_100"]["mean"]
        L.append(f"| {n} | {f(i)} | {f(o)} | {f(o - i)} |")
    (Path(a.out) / "test_summary.json").write_text(json.dumps(res, indent=1, default=float))
    (Path(a.out) / "e4_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def plan_sha_short(s):
    return s[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", choices=["test", "report"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs")
    ap.add_argument("--sel")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--plan-sha", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, help="스모크 전용")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    plan = load_plan(a)
    if "test" in a.stage:
        stage_test(a, plan)
    if "report" in a.stage:
        stage_report(a, plan)


if __name__ == "__main__":
    main()
