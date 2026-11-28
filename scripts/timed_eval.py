"""E3·E4 공통: 단일 장면 계획 함수의 시간 측정, 예산별 판정, 장면 대응 bootstrap.

계획서 7.1·7.3·7.4절을 따른다.
- 계획 함수 한 번 = 기존 경로 검사 → (무효면) 조건·난수 준비, 후보 생성, 동기화·CPU 전송,
  전체 선분 검사, 최단 유효 후보 선택. 시간은 이 전체를 잰다. 파일 저장과 여유 계산은 밖에 둔다.
- 예산 B 판정: 전체 시간이 B를 넘으면 시간 초과(우선). 예산 안이면 유효 후보가 있을 때 성공,
  없으면 후보에 비유한 수치가 있을 때 수치 오류, 아니면 무유효후보.
- 장면 점수: 같은 학습 시드에서 반복 성공률을 먼저 평균하고, 시드 평균을 장면 점수로 쓴다.
- 신뢰구간: parent_scene_id 군집을 장면 유형 구성별 층 안에서 복원 추출(2,000회, 백분위 95%).
  모든 방법에 같은 재표집을 적용해 방법 간 차이를 대응시킨다.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import exp_common  # noqa: F401,E402  (저장소 루트를 sys.path에 넣는다)
from replan2d.config import R
from replan2d.evaluate import generate_candidates, judge_scene
from replan2d.geometry import check_path, path_length
from replan2d.planner import plan_geometric
from e1_extend import signed_margin  # noqa: E402  (손계산 6사례로 검증한 함수)

BUDGETS_MS = (5.0, 20.0, 100.0)
SAMPLERS = (("ddpm", 64), ("ddim", 8), ("ddim", 16), ("ddim", 32))
GRID = [dict(kind="ddpm", sampler=s, S=S, K=K) for s, S in SAMPLERS for K in (1, 2, 4)]
BASELINES = [dict(kind="single", sampler=None, S=None, K=1),
             dict(kind="twohead", sampler=None, S=None, K=2),
             dict(kind="planner", sampler=None, S=None, K=1)]
REFERENCE = ["ddpm-ddpm64-K2", "ddpm-ddim16-K2"]       # 계획서 7.4절 기준 구성
WARMUP = 5


def cfg_id(cfg) -> str:
    if cfg["kind"] == "ddpm":
        return f"ddpm-{cfg['sampler']}{cfg['S']}-K{cfg['K']}"
    return cfg["kind"]


def cfg_from_id(name: str) -> dict:
    for c in GRID + BASELINES:
        if cfg_id(c) == name:
            return dict(c)
    raise KeyError(name)


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def clearance(path, obs) -> float:
    """최소 여유: 팽창 장애물까지의 부호 있는 거리와 축소 테이블 경계까지 거리 중 작은 값."""
    p = np.asarray(path, dtype=np.float64)
    table = float(np.min(np.minimum(p - R, (1 - R) - p)))
    return float(min(signed_margin(p, obs), table))


def plan_call(cfg, scene, model, sched, *, eval_seed, repeat, device):
    """계획 함수 한 번을 실행·계측하고 (기록, 반환 경로)를 돌려준다."""
    _sync(device)
    t0 = time.perf_counter()
    nominal = check_path(scene.nominal_path, scene.obstacle_after, scene.hand_xy, scene.goal_xy)
    if nominal.valid:                                   # 기존 경로가 유효하면 모델을 부르지 않는다
        t1 = time.perf_counter()
        rec = dict(called=False, total_ms=(t1 - t0) * 1e3, gen_ms=0.0, valid=True, n_cand=0, n_valid=0,
                   cand_side=[], cand_tags=[], nonfinite_any=False, selected_side="nominal",
                   valid_sides=[], both_covered=False, same_side_repeat=False)
        return rec, np.asarray(scene.nominal_path, dtype=np.float64)
    if cfg["kind"] == "planner":
        tg0 = time.perf_counter()
        res = plan_geometric(np.asarray(scene.hand_xy), np.asarray(scene.goal_xy),
                             np.asarray(scene.obstacle_after))
        tg1 = time.perf_counter()
        ok = bool(res.success) and check_path(res.path_16, scene.obstacle_after,
                                               scene.hand_xy, scene.goal_xy).valid
        t1 = time.perf_counter()
        path = np.asarray(res.path_16, dtype=np.float64) if ok else None
        side = res.side if ok else "none"
        rec = dict(called=True, total_ms=(t1 - t0) * 1e3, gen_ms=(tg1 - tg0) * 1e3, valid=ok, n_cand=1,
                   n_valid=int(ok), cand_side=[side], cand_tags=[[] if ok else ["planner_fail"]],
                   nonfinite_any=False, selected_side=side if ok else None,
                   valid_sides=[side] if ok else [], both_covered=False, same_side_repeat=False)
        return rec, path
    tg0 = time.perf_counter()
    paths = generate_candidates(cfg["kind"], model, [scene], cfg["K"], sampler=cfg["sampler"] or "ddpm",
                                S=cfg["S"] or 64, sched=sched, eval_seed=eval_seed, repeat=repeat,
                                device=device)                       # .cpu() 전송에서 동기화된다
    tg1 = time.perf_counter()
    j = judge_scene(scene, paths[0])
    t1 = time.perf_counter()
    path = paths[0][j["selected"]] if j["success"] else None
    rec = dict(called=True, total_ms=(t1 - t0) * 1e3, gen_ms=(tg1 - tg0) * 1e3, valid=bool(j["success"]),
               n_cand=int(j["K"]), n_valid=int(sum(j["cand_valid"])), cand_side=j["cand_side"],
               cand_tags=j["cand_tags"], nonfinite_any=any("nonfinite" in t for t in j["cand_tags"]),
               selected_side=j["selected_side"], valid_sides=j["valid_sides"],
               both_covered=bool(j["both_sides_covered"]), same_side_repeat=bool(j["same_side_repeat"]))
    return rec, path


def run_timed(cfgs, scenes, models, sched, *, repeats, eval_seed, device, out_path, log=print):
    """구성 × 학습 시드 × 반복 × 장면을 한 번씩 호출해 기록을 gzip JSONL로 쓴다.

    models: {seed: {"ddpm": m, "single": m, "twohead": m}}. 기하 계획기는 학습 시드가 없으므로
    seed=0으로 한 번만 측정한다(반복은 지연 변동 측정용).
    """
    n = 0
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        for cfg in cfgs:
            seeds = [0] if cfg["kind"] == "planner" else list(models)
            for seed in seeds:
                model = None if cfg["kind"] == "planner" else models[seed][cfg["kind"]]
                for i, s in enumerate(scenes[:WARMUP]):         # 워밍업 기록은 버린다
                    plan_call(cfg, s, model, sched, eval_seed=eval_seed, repeat=1000 + i, device=device)
                t_cfg = time.perf_counter()
                for r in range(repeats):
                    for s in scenes:
                        rec, path = plan_call(cfg, s, model, sched, eval_seed=eval_seed, repeat=r,
                                              device=device)
                        rec.update(cfg=cfg_id(cfg), seed=seed, repeat=r, scene_id=s.scene_id,
                                   scene_type=s.scene_type, parent=s.parent_scene_id,
                                   selected_length=None if path is None else path_length(path),
                                   selected_clearance=None if path is None else clearance(path, s.obstacle_after))
                        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        n += 1
                log(f"[timed] {cfg_id(cfg)} seed={seed} reps={repeats} scenes={len(scenes)} "
                    f"{time.perf_counter() - t_cfg:.1f}s", flush=True)
    return n


def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh]


def outcome(rec, budget_ms) -> str:
    if rec["total_ms"] > budget_ms:
        return "timeout"
    if rec["valid"]:
        return "success"
    if rec["nonfinite_any"]:
        return "numerical"
    return "no_valid"


def index_records(records):
    """{cfg: {seed: {scene_id: [기록, ...]}}}"""
    idx = {}
    for r in records:
        idx.setdefault(r["cfg"], {}).setdefault(r["seed"], {}).setdefault(r["scene_id"], []).append(r)
    return idx


def scene_scores(idx_cfg, scene_ids, fn):
    """장면 점수(반복 평균 → 시드 평균)와 시드별 전체 평균을 반환한다. fn(기록) -> 0/1 또는 None."""
    per_seed = {}
    for seed, by_scene in idx_cfg.items():
        vals = []
        for sid in scene_ids:
            v = [fn(r) for r in by_scene[sid]]
            v = [x for x in v if x is not None]
            vals.append(float(np.mean(v)) if v else np.nan)
        per_seed[seed] = np.array(vals)
    mat = np.stack([per_seed[s] for s in sorted(per_seed)])
    with np.errstate(invalid="ignore"):
        scene = np.nanmean(mat, axis=0) if np.isfinite(mat).any() else np.full(len(scene_ids), np.nan)
    seed_means = {s: float(np.nanmean(per_seed[s])) for s in sorted(per_seed)}
    return scene, seed_means


def select_per_budget(idx, scene_ids, cfg_names, budgets=BUDGETS_MS):
    """각 예산에서 시드 평균 검증 성공률이 가장 높은 구성. 동률이면 평균 전체 지연이 짧은 구성."""
    out = {}
    for B in budgets:
        rows = []
        for name in cfg_names:
            _, seed_means = scene_scores(idx[name], scene_ids, lambda r, B=B: float(outcome(r, B) == "success"))
            score = float(np.mean(list(seed_means.values())))
            lat = float(np.mean([r["total_ms"] for by in idx[name].values() for v in by.values() for r in v]))
            rows.append((round(score, 12), -lat, name, score, lat))
        rows.sort(reverse=True)
        best = rows[0]
        out[str(int(B))] = dict(cfg=best[2], val_success=best[3], val_mean_latency_ms=best[4],
                                runner_up=rows[1][2] if len(rows) > 1 else None)
    return out


def bootstrap_weights(scene_meta, n_boot=2000, seed=20261121):
    """군집(parent) 복원 추출 가중치 (n_boot, n_scenes). 층 = 군집에 속한 장면 유형 구성."""
    n = len(scene_meta)
    clusters = {}
    for i, m in enumerate(scene_meta):
        clusters.setdefault(m["parent"], []).append(i)
    strata = {}
    for members in clusters.values():
        key = tuple(sorted(scene_meta[i]["scene_type"] for i in members))
        strata.setdefault(key, []).append(members)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, n))
    for key in sorted(strata):
        cl = strata[key]
        M = np.zeros((len(cl), n))
        for c, members in enumerate(cl):
            M[c, members] = 1.0
        pick = rng.integers(len(cl), size=(n_boot, len(cl)))
        counts = np.stack([np.bincount(row, minlength=len(cl)) for row in pick]).astype(float)
        W += counts @ M
    return W


def boot_ci(W, values):
    """가중 평균의 점추정과 백분위 95% 구간. NaN 장면은 제외한다."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    point = float(np.mean(v[ok]))
    Wm = W[:, ok]
    stats = Wm @ v[ok] / Wm.sum(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def gpu_snapshot():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout
    except Exception as exc:                                    # nvidia-smi가 없는 맥 스모크
        return {"error": repr(exc)}
    load = Path("/proc/loadavg").read_text().split()[:3] if Path("/proc/loadavg").exists() else None
    return {"gpus": q.strip().splitlines(), "compute_apps": apps.strip().splitlines(), "loadavg": load,
            "self_pid": os.getpid()}


def gpu_note(env):
    """보고서용 GPU 점유 설명. 측정 프로세스 자신은 다른 작업으로 세지 않는다."""
    snap = env.get("before", {})
    apps = snap.get("compute_apps") or []
    me = snap.get("self_pid")
    if me is None:
        return (f"측정 중 GPU 프로세스 {len(apps)}개(측정 프로세스 자신 포함, 실행기가 시작 직전 다른 GPU 작업 0개를 확인)")
    others = [x for x in apps if x.split(",")[0].strip() != str(me)]
    return f"측정 프로세스 외 GPU 프로세스 {len(others)}개"


def gpu_name(env, default):
    return env.get("env", {}).get("gpu_name", default)


def unperturbed(scene):
    """교란 전 장애물(작업 영역 밖)로 바꾼 장면. 시스템 진단(불필요 호출률)에 쓴다."""
    return dataclasses.replace(scene, obstacle_after=list(scene.obstacle_before))


TAGS = ("obstacle", "table", "endpoint", "blocked_side", "mixed_side", "nonfinite", "shape", "planner_fail")


def summarize_cfg(idx_cfg, scene_ids, scene_types, budgets=BUDGETS_MS):
    """한 구성의 요약. 비율은 학습 시드별로 계산한 뒤 시드 평균·최소·최대를 낸다."""
    tmap = dict(zip(scene_ids, scene_types))
    seeds = sorted(idx_cfg)
    calls = {s: [r for sid in scene_ids for r in idx_cfg[s][sid]] for s in seeds}
    allc = [r for s in seeds for r in calls[s]]

    def seedstat(fn):
        v = [fn(calls[s]) for s in seeds]
        v = [x for x in v if x is not None and np.isfinite(x)]
        if not v:
            return None
        return dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)), by_seed=v)

    def rate(rs, f):
        rs = list(rs)
        return float(np.mean([f(r) for r in rs])) if rs else None

    out = {"n_calls": len(allc), "seeds": seeds}
    for B in budgets:
        key = str(int(B))
        out[f"success_{key}"] = seedstat(lambda rs, B=B: rate(rs, lambda r: outcome(r, B) == "success"))
        out[f"outcome_{key}"] = {o: seedstat(lambda rs, B=B, o=o: rate(rs, lambda r: outcome(r, B) == o))["mean"]
                                 for o in ("success", "timeout", "no_valid", "numerical")}
        out[f"success_{key}_by_type"] = {
            t: seedstat(lambda rs, B=B, t=t: rate((r for r in rs if tmap[r["scene_id"]] == t),
                                                  lambda r: outcome(r, B) == "success"))["mean"]
            for t in sorted(set(scene_types))}
    out["cand_valid"] = seedstat(lambda rs: sum(r["n_valid"] for r in rs) / max(1, sum(r["n_cand"] for r in rs)))
    out["cand_valid_by_type"] = {
        t: seedstat(lambda rs, t=t: (lambda q: sum(r["n_valid"] for r in q) / max(1, sum(r["n_cand"] for r in q)))(
            [r for r in rs if tmap[r["scene_id"]] == t]))["mean"] for t in sorted(set(scene_types))}
    both = lambda rs: [r for r in rs if tmap[r["scene_id"]] == "both"]
    out["both_covered"] = seedstat(lambda rs: rate(both(rs), lambda r: r["both_covered"]))
    out["same_side_repeat"] = seedstat(lambda rs: rate(rs, lambda r: r["same_side_repeat"]))
    sides = {}
    for r in both(allc):
        for sd, tg in zip(r["cand_side"], r["cand_tags"]):
            if not tg:                                  # 유효 후보의 방향
                sides[sd] = sides.get(sd, 0) + 1
    out["valid_side_counts_both"] = dict(sorted(sides.items()))
    tags = {t: 0 for t in TAGS}
    n_cand = 0
    for r in allc:
        n_cand += r["n_cand"]
        for tg in r["cand_tags"]:
            for t in tg:
                tags[t] = tags.get(t, 0) + 1
    out["cand_tag_rate"] = {t: tags[t] / max(1, n_cand) for t in tags}
    tot = np.array([r["total_ms"] for r in allc])
    gen = np.array([r["gen_ms"] for r in allc])
    out["latency_ms"] = dict(p50=float(np.percentile(tot, 50)), p95=float(np.percentile(tot, 95)),
                             mean=float(tot.mean()), gen_p50=float(np.percentile(gen, 50)),
                             gen_p95=float(np.percentile(gen, 95)))
    ok = [r for r in allc if r["valid"] and r["selected_length"] is not None]
    out["selected_length_mean"] = float(np.mean([r["selected_length"] for r in ok])) if ok else None
    out["selected_clearance"] = (dict(mean=float(np.mean([r["selected_clearance"] for r in ok])),
                                      p5=float(np.percentile([r["selected_clearance"] for r in ok], 5)))
                                 if ok else None)
    return out


def fmt(x, n=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def fmt_seed(st, n=3):
    """시드 평균(최소~최대)."""
    if st is None:
        return "-"
    if len(st["by_seed"]) == 1:
        return fmt(st["mean"], n)
    return f"{fmt(st['mean'], n)} ({fmt(st['min'], n)}~{fmt(st['max'], n)})"


def n_candidates(name: str) -> int:
    c = cfg_from_id(name)
    return int(c["K"])


def cover_cell(name, summ):
    """두 방향 확보율은 후보가 2개 이상인 구성에만 의미가 있다."""
    return "-" if n_candidates(name) < 2 else fmt_seed(summ["both_covered"])
