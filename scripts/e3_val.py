"""E3: 검증셋에서 K·S 12개 추론 구성과 기준선의 기한 내 성공률을 재고, 예산별 구성을 동결한다.

단계(--stage)
  estimate : 파일럿 앞 50장면에서 구성별 실제 소요를 재서 검증·테스트 작업량을 계산(계획서 7.4절).
  val      : val 300장면 × 학습 시드 3개 × 추론 반복 3회. 12개 DDPM 구성, 단일·두 후보 MLP.
             기하 계획기는 학습 시드가 없어 반복 3회만.
  freeze   : 예산별 구성 선택(시드 평균 성공률 최고, 동률이면 평균 지연이 짧은 구성)과 테스트 목록·반복 수·
             난수·bootstrap 설정·체크포인트 해시를 frozen_plan.json에 기록한다. 테스트 분할은 읽지 않는다.
  report   : e3_tables.md

측정 조건: 학습과 다른 GPU 작업을 멈춘 뒤 같은 장비(cuda:0)에서 장면 하나씩 호출한다. 구성마다 워밍업 5회.

사용법(서버, project/):
    python scripts/e3_val.py --stage estimate val freeze report --data ../data --runs ../runs/e2 \\
        --sel results/e2/selection.json --out results/e3 --device cuda:0
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import timed_eval as te
from exp_common import env_info, git_rev  # noqa: E402
from replan2d.data import load_split  # noqa: E402
from replan2d.diffusion import cosine_schedule  # noqa: E402
from replan2d.train import load_checkpoint  # noqa: E402

VAL_REPEATS = 3
TEST_REPEATS = 5
VAL_EVAL_SEED = 2611                      # E2 체크포인트 선택과 같은 val 난수
TEST_EVAL_SEED = 3011                     # 테스트 전용. val과 다르게 둔다
BOOT = dict(n_boot=2000, seed=20261121)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_models(sel_path, runs, device, seeds=None):
    sel = json.loads(Path(sel_path).read_text())["selection"]
    seeds = seeds or [int(s) for s in sel["ddpm"]["checkpoints"]]
    models, ckpts = {}, {}
    for seed in seeds:
        models[seed] = {}
        for kind in ("ddpm", "single", "twohead"):
            rel = sel[kind]["checkpoints"][str(seed)]
            model, meta = load_checkpoint(Path(runs) / rel, device, use_ema=True)
            models[seed][kind] = model
            ckpts.setdefault(kind, {})[str(seed)] = {"path": rel, "update": meta["update"],
                                                     "sha256": sha256(Path(runs) / rel)}
    return models, ckpts


def stage_estimate(a, sched, models):
    scenes = load_split(Path(a.data) / "pilot")[0][:50]
    first = {min(models): models[min(models)]}
    path = Path(a.out) / "estimate_records.jsonl.gz"
    te.run_timed(te.GRID + te.BASELINES, scenes, first, sched, repeats=1, eval_seed=99, device=a.device,
                 out_path=path)
    recs = te.read_records(path)
    mean = {}
    for r in recs:
        mean.setdefault(r["cfg"], []).append(r["total_ms"])
    mean = {k: float(np.mean(v)) for k, v in mean.items()}
    n_seed = len(models)
    val_s = sum(m * 300 * VAL_REPEATS * (1 if k == "planner" else n_seed) for k, m in mean.items()) / 1e3
    slow = sorted((m for k, m in mean.items() if k.startswith("ddpm")), reverse=True)[:3]
    test_worst = (sum(slow) + mean["ddpm-ddpm64-K2"] + mean["ddpm-ddim16-K2"]
                  + mean["single"] + mean["twohead"]) * 600 * TEST_REPEATS * n_seed / 1e3
    est = {"pilot_scenes": len(scenes), "mean_ms": mean, "projected_val_seconds": val_s,
           "projected_test_seconds_worst": test_worst, "gpu": te.gpu_snapshot()}
    (Path(a.out) / "workload.json").write_text(json.dumps(est, indent=1))
    path.unlink()
    print(f"[estimate] val ≈ {val_s:.0f}s, test(최대) ≈ {test_worst:.0f}s", flush=True)
    for k, m in mean.items():
        print(f"  {k:18s} {m:7.2f} ms", flush=True)


def stage_val(a, sched, models):
    scenes = load_split(Path(a.data) / "val")[0][:a.limit]
    env = {"before": te.gpu_snapshot(), "env": env_info(a.device), "torch_threads": torch.get_num_threads(),
           "code_rev": git_rev(), "started_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    t0 = time.perf_counter()
    n = te.run_timed(te.GRID + te.BASELINES, scenes, models, sched, repeats=VAL_REPEATS,
                     eval_seed=VAL_EVAL_SEED, device=a.device, out_path=Path(a.out) / "val_records.jsonl.gz")
    env.update(after=te.gpu_snapshot(), n_records=n, seconds=time.perf_counter() - t0)
    (Path(a.out) / "val_env.json").write_text(json.dumps(env, ensure_ascii=False, indent=1))


def stage_freeze(a, ckpts):
    scenes = load_split(Path(a.data) / "val")[0][:a.limit]
    ids = [s.scene_id for s in scenes]
    idx = te.index_records(te.read_records(Path(a.out) / "val_records.jsonl.gz"))
    mapping = te.select_per_budget(idx, ids, [te.cfg_id(c) for c in te.GRID])
    test_ddpm = list(dict.fromkeys([m["cfg"] for m in mapping.values()] + te.REFERENCE))
    manifest = json.loads((Path(a.data) / "manifest.json").read_text())
    plan = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "code_rev": git_rev(),
        "budgets_ms": list(te.BUDGETS_MS), "budget_mapping": mapping,
        "selection_rule": "각 예산에서 3개 학습 시드의 평균 val 성공률이 가장 높은 DDPM 구성, 동률이면 평균 전체 지연이 짧은 구성",
        "test_cfgs": test_ddpm + [te.cfg_id(c) for c in te.BASELINES],
        "test_splits": ["id_test", "ood_test"], "test_repeats": TEST_REPEATS, "test_eval_seed": TEST_EVAL_SEED,
        "val_repeats": VAL_REPEATS, "val_eval_seed": VAL_EVAL_SEED, "bootstrap": BOOT,
        "bootstrap_rule": "parent_scene_id 군집을 장면 유형 구성 층 안에서 복원 추출, 백분위 95%, 모든 방법에 같은 재표집",
        "weights": "ema", "checkpoints": ckpts, "device": a.device,
        "data_sha256": {k: manifest.get(k, {}).get("sha256") for k in ("train", "val", "id_test", "ood_test")},
        "val_scene_limit": a.limit,
    }
    path = Path(a.out) / "frozen_plan.json"
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    print(f"[freeze] {path} sha256={sha256(path)}", flush=True)
    for B, m in mapping.items():
        print(f"  B={B} ms -> {m['cfg']} (val {m['val_success']:.3f}, {m['val_mean_latency_ms']:.2f} ms)")


def stage_report(a):
    scenes = load_split(Path(a.data) / "val")[0][:a.limit]
    ids, types = [s.scene_id for s in scenes], [s.scene_type for s in scenes]
    idx = te.index_records(te.read_records(Path(a.out) / "val_records.jsonl.gz"))
    plan = json.loads((Path(a.out) / "frozen_plan.json").read_text())
    env = json.loads((Path(a.out) / "val_env.json").read_text())
    summ = {name: te.summarize_cfg(idx[name], ids, types) for name in idx}
    (Path(a.out) / "val_summary.json").write_text(json.dumps(summ, indent=1))
    f, fs = te.fmt, te.fmt_seed
    L = ["# E3 검증 비교와 예산별 구성 동결", "",
         f"val 300장면(양쪽 150, 위쪽만 75, 아래쪽만 75), 학습 시드 3개, 추론 반복 {VAL_REPEATS}회, EMA 가중치, "
         f"장면 하나씩 호출. 측정 장비 {te.gpu_name(env, a.device)}. 측정 전 GPU 메모리 {env['before'].get('gpus')}, "
         f"{te.gpu_note(env)}.", "",
         "성공 = 계획 함수 호출부터 최종 경로 반환까지의 시간이 예산 이내이고 반환 경로가 공통 검사기를 통과. "
         "괄호는 학습 시드 3개의 최소~최대.", "",
         "## 예산별 선택(테스트 전 동결)", "", "| 예산 | 선택 구성 | val 성공률 | 평균 지연(ms) | 차순위 |",
         "|---|---|---|---|---|"]
    for B, m in plan["budget_mapping"].items():
        L.append(f"| {B} ms | {m['cfg']} | {f(m['val_success'])} | {f(m['val_mean_latency_ms'], 2)} | {m['runner_up']} |")
    L += ["", f"테스트 목록: {', '.join(plan['test_cfgs'])}. 반복 {plan['test_repeats']}회, 난수 {plan['test_eval_seed']}.",
          "", "## 구성별 기한 내 성공률", "",
          "| 구성 | 5 ms | 20 ms | 100 ms | 후보 유효율 | 양쪽 장면 두 방향 확보 | 지연 p50 / p95 (ms) | 생성 p50 (ms) |",
          "|---|---|---|---|---|---|---|---|"]
    order = [te.cfg_id(c) for c in te.GRID + te.BASELINES]
    for name in order:
        s = summ[name]
        lat = s["latency_ms"]
        L.append(f"| {name} | {fs(s['success_5'])} | {fs(s['success_20'])} | {fs(s['success_100'])} | "
                 f"{fs(s['cand_valid'])} | {te.cover_cell(name, s)} | {f(lat['p50'], 2)} / {f(lat['p95'], 2)} | "
                 f"{f(lat['gen_p50'], 2)} |")
    L += ["", "## 장면 유형별 성공률(100 ms)과 후보 유효율", "",
          "| 구성 | 양쪽 성공 | 위쪽만 성공 | 아래쪽만 성공 | 양쪽 후보 유효 | 위쪽만 후보 유효 | 아래쪽만 후보 유효 |",
          "|---|---|---|---|---|---|---|"]
    for name in order:
        s = summ[name]
        b, c = s["success_100_by_type"], s["cand_valid_by_type"]
        L.append(f"| {name} | {f(b.get('both'))} | {f(b.get('up_only'))} | {f(b.get('down_only'))} | "
                 f"{f(c.get('both'))} | {f(c.get('up_only'))} | {f(c.get('down_only'))} |")
    L += ["", "## 후보 실패 태그 비율(전체 후보 대비, 중복 가능)", "",
          "| 구성 | 장애물 교차 | 테이블 이탈 | 막힌 방향 | 혼합 방향 | 비유한 수치 | 같은 방향 반복(호출 대비) |",
          "|---|---|---|---|---|---|---|"]
    for name in order:
        s = summ[name]
        t = s["cand_tag_rate"]
        L.append(f"| {name} | {f(t['obstacle'])} | {f(t['table'])} | {f(t['blocked_side'])} | {f(t['mixed_side'])} | "
                 f"{f(t['nonfinite'])} | {fs(s['same_side_repeat'])} |")
    L += ["", "## 실패 분류(호출 대비, 시드 평균)", "", "| 구성 | 예산 | 성공 | 시간 초과 | 무유효후보 | 수치 오류 |",
          "|---|---|---|---|---|---|"]
    for name in order:
        for B in ("5", "20", "100"):
            o = summ[name][f"outcome_{B}"]
            L.append(f"| {name} | {B} ms | {f(o['success'])} | {f(o['timeout'])} | {f(o['no_valid'])} | {f(o['numerical'])} |")
    (Path(a.out) / "e3_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", choices=["estimate", "val", "freeze", "report"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs")
    ap.add_argument("--sel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, help="스모크 전용: val 앞 N장면만")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    sched = cosine_schedule(64)
    models = ckpts = None
    if set(a.stage) & {"estimate", "val", "freeze"}:
        models, ckpts = load_models(a.sel, a.runs, a.device)
    for st in ("estimate", "val", "freeze", "report"):
        if st not in a.stage:
            continue
        if st == "estimate":
            stage_estimate(a, sched, models)
        elif st == "val":
            stage_val(a, sched, models)
        elif st == "freeze":
            stage_freeze(a, ckpts)
        else:
            stage_report(a)


if __name__ == "__main__":
    main()
