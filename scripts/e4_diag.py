"""시스템 진단(계획서 4.2절·7.1절). 주 재계획 성공률의 분모에 넣지 않는다.

진단 장면은 id_test에서 장면 유형별 앞 20개(양쪽·위쪽만·아래쪽만, 총 60개)를 골라 만든다.
  nodist     : 장애물을 교란 전 위치(작업 영역 밖)로 둔다. 기존 경로가 유효하므로 모델을 부르면 안 된다.
  impossible : 장애물의 세로 범위를 테이블 전체(0~1)로 늘린다. 팽창 장애물이 위·아래 경계를 모두 이으므로
               유효 경로가 없고, 실행 흐름은 정지를 결정해야 한다.
정지는 공통 검사기와 실행 흐름이 내리는 결정이다. 모델이 불가능성을 학습했다는 근거로 쓰지 않는다.

사용법(서버, project/):
    python scripts/e4_diag.py --stage run report --data ../data --runs ../runs/e2 --sel results/e2/selection.json \\
        --plan results/e3/frozen_plan.json --plan-sha <sha256> --out results/e4_diag --device cuda:0
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

import timed_eval as te
from e3_val import load_models
from e4_test import load_plan
from replan2d.data import load_split
from replan2d.diffusion import cosine_schedule
from replan2d.geometry import check_path

N_PER_TYPE = 20
DIAG_EVAL_SEED = 4111
KINDS = ("nodist", "impossible")


def pick(scenes):
    out = []
    for kind in ("both", "up_only", "down_only"):
        out += [s for s in scenes if s.scene_type == kind][:N_PER_TYPE]
    return out


def make_diag(scenes, kind):
    res = []
    for s in pick(scenes):
        if kind == "nodist":
            d = te.unperturbed(s)
            sides = ["up", "down"]
        else:
            x1, _, x2, _ = s.obstacle_after
            d = dataclasses.replace(s, obstacle_after=[x1, 0.0, x2, 1.0])
            sides = []
        res.append(dataclasses.replace(d, scene_id=f"{kind}-{s.scene_id}", parent_scene_id=f"{kind}-{s.parent_scene_id}",
                                       split=f"diag_{kind}", feasible_sides=sides,
                                       nominal_blocked=not check_path(d.nominal_path, d.obstacle_after,
                                                                      d.hand_xy, d.goal_xy).valid))
    return res


def stage_run(a, plan):
    seeds = [int(s) for s in plan["checkpoints"]["ddpm"]]
    models, ckpts = load_models(a.sel, a.runs, a.device, seeds)
    for kind, by in plan["checkpoints"].items():
        for s, info in by.items():
            if ckpts[kind][s]["sha256"] != info["sha256"]:
                raise SystemExit(f"체크포인트 해시 불일치: {kind} s{s}")
    sched = cosine_schedule(64)
    cfgs = [te.cfg_from_id(n) for n in plan["test_cfgs"]]
    base = load_split(Path(a.data) / "id_test")[0]
    for kind in KINDS:
        scenes = make_diag(base, kind)
        want_blocked = kind == "impossible"
        bad = [s.scene_id for s in scenes if s.nominal_blocked != want_blocked]
        if bad:
            raise SystemExit(f"진단 장면 구성 오류: {kind} {bad[:3]}")
        te.run_timed(cfgs, scenes, models, sched, repeats=1, eval_seed=DIAG_EVAL_SEED, device=a.device,
                     out_path=Path(a.out) / f"{kind}_records.jsonl.gz")


def stage_report(a, plan):
    L = ["# 시스템 진단", "",
         f"id_test에서 장면 유형별 앞 {N_PER_TYPE}개(총 {3 * N_PER_TYPE}장면)로 만든 진단 장면. 동결 구성 그대로, 학습 시드 3개 × 1회"
         f"(기하 계획기는 1회), 난수 {DIAG_EVAL_SEED}. 주 성공률에는 넣지 않는다.", ""]
    out = {}
    recs = {k: te.read_records(Path(a.out) / f"{k}_records.jsonl.gz") for k in KINDS}
    L += ["## 교란 없음: 불필요한 호출", "",
          "| 구성 | 호출 수 | 기록 수 | 불필요 호출률 | 기존 경로 반환 | 지연 p50 / p95 (ms) |", "|---|---|---|---|---|---|"]
    for name in plan["test_cfgs"]:
        r = [x for x in recs["nodist"] if x["cfg"] == name]
        lat = np.array([x["total_ms"] for x in r])
        called = sum(x["called"] for x in r)
        kept = sum(x["selected_side"] == "nominal" and x["valid"] for x in r)
        out[f"nodist|{name}"] = dict(n=len(r), called=called, kept=kept, p50=float(np.median(lat)),
                                     p95=float(np.quantile(lat, 0.95)))
        L.append(f"| {name} | {called} | {len(r)} | {called / len(r):.3f} | {kept / len(r):.3f} | "
                 f"{np.median(lat):.3f} / {np.quantile(lat, 0.95):.3f} |")
    L += ["", "## 불가능 장면: 정지 결정", "",
          "정지 = 유효 경로를 반환하지 않음. 잘못된 경로 반환 = 공통 검사기를 통과하지 못한 경로를 내보낸 경우(0이어야 함).", "",
          "| 구성 | 기록 수 | 정지율 | 잘못된 경로 반환 | 정지 결정까지 p50 / p95 (ms) | 후보 실패 태그(후보 대비) |",
          "|---|---|---|---|---|---|"]
    for name in plan["test_cfgs"]:
        r = [x for x in recs["impossible"] if x["cfg"] == name]
        lat = np.array([x["total_ms"] for x in r])
        stop = sum(not x["valid"] for x in r)
        wrong = sum(bool(x["valid"]) for x in r)
        n_c = sum(x["n_cand"] for x in r)
        tags = {}
        for x in r:
            for t in x["cand_tags"]:
                for tag in t:
                    tags[tag] = tags.get(tag, 0) + 1
        tag_s = ", ".join(f"{k} {v / n_c:.2f}" for k, v in sorted(tags.items(), key=lambda kv: -kv[1])) if n_c else "-"
        out[f"impossible|{name}"] = dict(n=len(r), stop=stop, wrong=wrong, p50=float(np.median(lat)),
                                         p95=float(np.quantile(lat, 0.95)), tags=tags, n_cand=n_c)
        L.append(f"| {name} | {len(r)} | {stop / len(r):.3f} | {wrong} | {np.median(lat):.2f} / "
                 f"{np.quantile(lat, 0.95):.2f} | {tag_s} |")
    (Path(a.out) / "diag_summary.json").write_text(json.dumps(out, indent=1))
    (Path(a.out) / "diag_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", choices=["run", "report"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs")
    ap.add_argument("--sel")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--plan-sha", required=True)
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
        stage_report(a, plan)


if __name__ == "__main__":
    main()
