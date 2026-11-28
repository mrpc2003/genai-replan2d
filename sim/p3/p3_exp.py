"""P3 실험 실행기: 체크포인트 선택 → val 구성 비교 → 동결 → 테스트 → 표.

2D E2~E4와 같은 규칙을 관절 공간에 옮긴다.
  select : 세 시드 평균 val 성공률이 가장 높은 저장 지점(동률이면 이른 지점)을 모델별로 하나 고른다.
  val    : val 앞 300장면 × 시드 3 × 반복 3으로 DDPM 12구성(DDPM64·DDIM16·DDIM8 × K=1,2,4,8)과
           단일·두 후보 MLP, Lula RRT를 장면 하나씩 계측한다.
  freeze : 예산별 DDPM 구성(시드 평균 기한 내 성공률 최고, 동률이면 평균 지연이 짧은 구성)과 테스트 목록을
           frozen_plan.json에 기록한다. 테스트 분할은 읽지 않는다.
  test   : --plan-sha가 맞을 때만 test 500장면 × 시드 3 × 반복 5를 계측한다. 재생용 경로(시드 첫째·반복 0)도 남긴다.
  report : p3_tables.md

예산: 10·20·100 ms. 처음에는 학습과 겹친 파일럿 지연(무작위 모델 35 ms, RRT 31 ms)을 보고 20·50·200 ms로 잡았다.
그런데 GPU를 혼자 쓴 점검(val 8장면)에서는 DDPM64가 약 16 ms, DDIM8이 약 5.4 ms, 두 후보 MLP가 3.7 ms,
RRT 중앙값이 17.5 ms였다. 이 예산이면 50·200 ms에서 모든 방법이 통과해 구분이 되지 않으므로 test를 열기 전에 다시 정했다.
10 ms는 DDIM만, 20 ms는 DDPM64까지 들어가는 경계이고, 100 ms는 여유 기준이다.
RRT는 최대 1,000 ms·8회까지 재시도한다. 예산 안 성공은 기록된 총 시간으로 판정하므로 결과가 같고, '기한 없음' 열만 의미가 생긴다.
측정: 학습과 다른 GPU 작업을 멈춘 뒤 cuda:0. 구성마다 워밍업 5회. RRT는 CPU 단일 스레드.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import env  # noqa: E402
import p3data  # noqa: E402
import p3eval  # noqa: E402
from replan2d.diffusion import cosine_schedule  # noqa: E402
from train_p3 import build  # noqa: E402

BUDGETS_MS = (10.0, 20.0, 100.0)
SEEDS = (11, 29, 47)
KINDS = ("ddpm", "single", "twohead")
SAMPLERS = (("ddpm", 64), ("ddim", 16), ("ddim", 8))
GRID = [dict(kind="ddpm", sampler=s, S=S, K=K) for s, S in SAMPLERS for K in (1, 2, 4, 8)]
BASELINES = [dict(kind="single", sampler=None, S=None, K=1), dict(kind="twohead", sampler=None, S=None, K=2),
             dict(kind="rrt", sampler=None, S=None, K=1)]
REFERENCE = ["ddpm-ddpm64-K4", "ddpm-ddim16-K4"]
VAL_LIMIT, VAL_REPEATS, TEST_REPEATS = 300, 3, 5
VAL_EVAL_SEED, TEST_EVAL_SEED = 2611, 3011
WARMUP = 5
BOOT = dict(n_boot=2000, seed=20261121)
RRT_MAX_MS, RRT_MAX_TRIES = 1000.0, 8


def cfg_id(c):
    return f"ddpm-{c['sampler']}{c['S']}-K{c['K']}" if c["kind"] == "ddpm" else c["kind"]


def cfg_from_id(name):
    for c in GRID + BASELINES:
        if cfg_id(c) == name:
            return dict(c)
    raise KeyError(name)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


CODE_FILES = ("env.py", "scenes.py", "p3data.py", "p3eval.py", "train_p3.py", "p3_exp.py")


def code_sha():
    return {f: sha256(HERE / f) for f in CODE_FILES}


def test_splits(data):
    return ["test"] + (["ood_test"] if (Path(data) / "ood_test.npz").exists() else [])


def git_rev():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def gpu_snapshot():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout
    except Exception as exc:
        return {"error": repr(exc)}
    return {"gpus": q.strip().splitlines(), "compute_apps": apps.strip().splitlines(),
            "loadavg": Path("/proc/loadavg").read_text().split()[:3]}


def scenes_of(ds, limit=None):
    n = ds.n if limit is None else min(limit, ds.n)
    out = []
    for i in range(n):
        out.append(dict(qs=ds.raw["qs"][i], qg=ds.raw["qg"][i], box=ds.raw["box"][i],
                        scene_id=str(ds.raw["scene_id"][i]), kind=str(ds.raw["kind"][i])))
    return out


def load_models(runs, update_by_kind, dev):
    models = {}
    for kind, u in update_by_kind.items():
        for s in SEEDS:
            p = Path(runs) / f"{kind}_s{s}" / f"ckpt_{u:06d}.pt"
            ck = torch.load(p, map_location=dev, weights_only=True)
            m = build(kind).to(dev)
            m.load_state_dict(ck["ema"])
            models[(kind, s)] = (m.eval(), str(p))
    return models


def run_timed(cfgs, scenes, models, arm, cpu_arm, sched, repeats, eval_seed, dev, out_path, keep_paths=None):
    """구성 × 시드 × 반복 × 장면 기록을 jsonl.gz로 쓴다. keep_paths는 (cfg, seed, repeat) 집합."""
    n = 0
    paths = []
    rrt = None
    with gzip.open(out_path, "wt") as f:
        for c in cfgs:
            name = cfg_id(c)
            if c["kind"] == "rrt":
                rrt = rrt or p3eval.RRTPlanner(cpu_arm, max_ms=RRT_MAX_MS, max_tries=RRT_MAX_TRIES)
                units = [(None, rrt)]
            else:
                units = [(s, p3eval.ModelPlanner(arm, c["kind"], models[(c["kind"], s)][0], sched, K=c["K"],
                                                  sampler=c["sampler"] or "ddpm", S=c["S"] or 64,
                                                  eval_seed=eval_seed, dev=dev)) for s in SEEDS]
            for seed, pl in units:
                for sc in scenes[:WARMUP]:
                    pl.plan(sc, repeat=99)
                for r in range(repeats):
                    for sc in scenes:
                        rec, P = pl.plan(sc, repeat=r)
                        slim = {k: rec.get(k) for k in ("called", "total_ms", "gen_ms", "success", "n_valid",
                                                        "selected_mode", "selected_length", "selected_clear",
                                                        "valid_modes", "tries", "found", "fail_tags", "n_waypoints")}
                        slim.update(cfg=name, seed=seed, repeat=r, scene_id=sc["scene_id"], scene_kind=sc["kind"])
                        f.write(json.dumps(slim) + "\n")
                        n += 1
                        if keep_paths and (name, seed, r) in keep_paths and P is not None:
                            paths.append(dict(cfg=name, seed=seed, repeat=r, scene_id=sc["scene_id"],
                                              path=np.asarray(P, dtype=float).round(6).tolist()))
                print(f"  {name} seed={seed} done ({time.strftime('%H:%M:%S')})", flush=True)
    return n, paths


def read_records(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(line) for line in f]


def in_budget(r, B):
    return bool(r["success"]) and r["total_ms"] <= B


def per_scene(recs, name, fn):
    """장면별 (시드·반복 평균) 값과 시드별 평균."""
    by_scene, by_seed = {}, {}
    for r in recs:
        if r["cfg"] != name:
            continue
        v = fn(r)
        by_scene.setdefault(r["scene_id"], []).append(v)
        by_seed.setdefault(r["seed"], []).append(v)
    return ({k: float(np.mean(v)) for k, v in by_scene.items()},
            {k: float(np.mean(v)) for k, v in by_seed.items()})


def stage_select(a):
    sel = {}
    for kind in KINDS:
        curves = []
        for s in SEEDS:
            rows = [json.loads(x) for x in (Path(a.runs) / f"{kind}_s{s}" / "val_log.jsonl").read_text().splitlines()]
            curves.append(rows)
        ups = [r["update"] for r in curves[0]]
        assert all([r["update"] for r in c] == ups for c in curves), "시드 간 저장 지점이 다름"
        mean = [float(np.mean([c[i]["success"] for c in curves])) for i in range(len(ups))]
        best = max(range(len(ups)), key=lambda i: (round(mean[i], 9), -ups[i]))
        sel[kind] = dict(update=ups[best], val_success_mean=mean[best],
                         val_success_by_seed=[c[best]["success"] for c in curves],
                         cover_both_mean=float(np.mean([c[best]["cover_both"] or 0 for c in curves])),
                         base_cfg=p3eval.BASE[kind], curve_mean=dict(zip(map(str, ups), mean)))
        print(kind, ups[best], f"{mean[best]:.3f}", flush=True)
    (Path(a.out) / "selection.json").write_text(json.dumps(sel, indent=1))


def common(a, need_models=True):
    dev = torch.device(a.device)
    arm = env.Arm(a.self_matrix, device=dev)
    cpu_arm = env.Arm(a.self_matrix, device="cpu")
    sched = cosine_schedule(64)
    models = None
    if need_models:
        sel = json.loads((Path(a.out) / "selection.json").read_text())
        models = load_models(a.runs, {k: sel[k]["update"] for k in KINDS}, dev)
    return dev, arm, cpu_arm, sched, models


def stage_val(a):
    torch.set_num_threads(1)
    dev, arm, cpu_arm, sched, models = common(a)
    va = p3data.P3Set(Path(a.data) / "val.npz", arm)
    scenes = scenes_of(va, VAL_LIMIT)
    meta = {"before": gpu_snapshot(), "code_rev": git_rev(), "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None}
    t0 = time.perf_counter()
    n, _ = run_timed(GRID + BASELINES, scenes, models, arm, cpu_arm, sched, VAL_REPEATS, VAL_EVAL_SEED, dev,
                     Path(a.out) / "val_records.jsonl.gz")
    meta.update(after=gpu_snapshot(), n_records=n, seconds=time.perf_counter() - t0)
    (Path(a.out) / "val_env.json").write_text(json.dumps(meta, indent=1))


def stage_freeze(a):
    recs = read_records(Path(a.out) / "val_records.jsonl.gz")
    mapping = {}
    for B in BUDGETS_MS:
        rows = []
        for c in GRID:
            name = cfg_id(c)
            _, seed_mean = per_scene(recs, name, lambda r, B=B: float(in_budget(r, B)))
            score = float(np.mean(list(seed_mean.values())))
            lat = float(np.mean([r["total_ms"] for r in recs if r["cfg"] == name]))
            rows.append((round(score, 12), -lat, name, score, lat))
        rows.sort(reverse=True)
        mapping[str(int(B))] = dict(cfg=rows[0][2], val_success=rows[0][3], val_mean_latency_ms=rows[0][4],
                                    runner_up=rows[1][2])
    sel = json.loads((Path(a.out) / "selection.json").read_text())
    ck = {f"{k}_s{s}": sha256(Path(a.runs) / f"{k}_s{s}" / f"ckpt_{sel[k]['update']:06d}.pt")
          for k in KINDS for s in SEEDS}
    test_ddpm = list(dict.fromkeys([m["cfg"] for m in mapping.values()] + REFERENCE))
    plan = dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), code_rev=git_rev(),
                budgets_ms=list(BUDGETS_MS), budget_mapping=mapping,
                selection_rule="각 예산에서 3개 학습 시드의 평균 val 기한 내 성공률이 가장 높은 DDPM 구성, 동률이면 평균 지연이 짧은 구성",
                test_cfgs=test_ddpm + [cfg_id(c) for c in BASELINES], test_repeats=TEST_REPEATS,
                test_eval_seed=TEST_EVAL_SEED, val_repeats=VAL_REPEATS, val_eval_seed=VAL_EVAL_SEED,
                val_scene_limit=VAL_LIMIT, seeds=list(SEEDS), bootstrap=BOOT,
                bootstrap_rule="test 장면 단위 복원 추출, 백분위 95%, 모든 방법에 같은 재표집",
                rrt=dict(max_ms=RRT_MAX_MS, max_tries=RRT_MAX_TRIES, config=env.RRT_CFG),
                checkpoints={k: dict(update=sel[k]["update"]) for k in KINDS}, checkpoint_sha256=ck,
                data_sha256={s: sha256(Path(a.data) / f"{s}.npz") for s in ["train", "val"] + test_splits(a.data)},
                test_splits=test_splits(a.data), code_sha256=code_sha(), device=a.device, weights="ema")
    p = Path(a.out) / "frozen_plan.json"
    p.write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    print(f"[freeze] {p} sha256={sha256(p)}", flush=True)
    for B, m in mapping.items():
        print(f"  B={B} ms -> {m['cfg']} (val {m['val_success']:.3f}, {m['val_mean_latency_ms']:.2f} ms)", flush=True)


def stage_test(a):
    p = Path(a.out) / "frozen_plan.json"
    got = sha256(p)
    if not a.plan_sha or got != a.plan_sha:
        raise SystemExit(f"frozen_plan.json sha256 불일치: {got} != {a.plan_sha}")
    plan = json.loads(p.read_text())
    if code_sha() != plan["code_sha256"]:
        raise SystemExit("동결 후 코드가 바뀌었다: " + json.dumps({k: v for k, v in code_sha().items()
                                                         if plan["code_sha256"].get(k) != v}))
    for k, h in plan["checkpoint_sha256"].items():
        kind, s = k.rsplit("_s", 1)
        assert sha256(Path(a.runs) / k / f"ckpt_{plan['checkpoints'][kind]['update']:06d}.pt") == h, k
    torch.set_num_threads(1)
    dev, arm, cpu_arm, sched, models = common(a)
    cfgs = [cfg_from_id(n) for n in plan["test_cfgs"]]
    keep = {(cfg_id(c), None if c["kind"] == "rrt" else SEEDS[0], 0) for c in cfgs}
    for split in plan["test_splits"]:
        assert sha256(Path(a.data) / f"{split}.npz") == plan["data_sha256"][split], split
        te = p3data.P3Set(Path(a.data) / f"{split}.npz", arm)
        scenes = scenes_of(te)
        meta = {"split": split, "before": gpu_snapshot(), "code_sha256": code_sha(),
                "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None, "plan_sha256": got}
        t0 = time.perf_counter()
        print(f"[test] {split} {len(scenes)}장면", flush=True)
        n, paths = run_timed(cfgs, scenes, models, arm, cpu_arm, sched, plan["test_repeats"], plan["test_eval_seed"],
                             dev, Path(a.out) / f"{split}_records.jsonl.gz", keep_paths=keep)
        meta.update(after=gpu_snapshot(), n_records=n, seconds=time.perf_counter() - t0)
        (Path(a.out) / f"{split}_env.json").write_text(json.dumps(meta, indent=1))
        with gzip.open(Path(a.out) / f"{split}_paths.jsonl.gz", "wt") as f:
            for row in paths:
                f.write(json.dumps(row) + "\n")


def boot_weights(n, n_boot, seed):
    rng = np.random.default_rng(seed)
    pick = rng.integers(n, size=(n_boot, n))
    return np.stack([np.bincount(row, minlength=n) for row in pick]).astype(float)


def ci(W, v):
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(v)
    st = W[:, ok] @ v[ok] / W[:, ok].sum(axis=1)
    lo, hi = np.percentile(st, [2.5, 97.5])
    return float(v[ok].mean()), float(lo), float(hi)


def table(recs, names, ids, W, title, budgets):
    lines = [f"### {title}", "", "| 방법 | " + " | ".join(f"{int(B)} ms 성공" for B in budgets) +
             " | 기한 없음 성공 | 지연 중앙값(ms) | 지연 p95(ms) | 선택 경로 길이(rad) | 최소 여유(m) | 한 호출 두 방식 | 반복 간 두 방식 |",
             "|---" * (len(budgets) + 8) + "|"]
    summary = {}
    for name in names:
        cells, row = [], {}
        for B in list(budgets) + [float("inf")]:
            sc, sd = per_scene(recs, name, lambda r, B=B: float(in_budget(r, B)))
            pt, lo, hi = ci(W, [sc.get(i, np.nan) for i in ids])
            seeds = [v for k, v in sd.items() if k is not None]
            rng = f" ({min(seeds):.3f}~{max(seeds):.3f})" if len(seeds) > 1 else ""
            cells.append(f"{pt:.3f} [{lo:.3f}, {hi:.3f}]{rng}")
            row[str(B)] = dict(point=pt, lo=lo, hi=hi, seed_means=sd)
        rs = [r for r in recs if r["cfg"] == name]
        lat = np.array([r["total_ms"] for r in rs])
        ln = [r["selected_length"] for r in rs if r["success"] and r["selected_length"] is not None]
        cl = [r["selected_clear"] for r in rs if r["success"] and r["selected_clear"] is not None]
        modes = {}
        for r in rs:
            if r["scene_kind"] == "both" and r["success"]:
                modes.setdefault((r["seed"], r["scene_id"]), set()).add(r["selected_mode"])
        both = [len({"over", "near"} & m) == 2 for m in modes.values()]
        one = [set(r["valid_modes"]) >= {"over", "near"} for r in rs
               if r["scene_kind"] == "both" and r.get("called") and r.get("valid_modes") is not None]
        cells += [f"{np.median(lat):.2f}", f"{np.percentile(lat, 95):.2f}", f"{np.mean(ln):.3f}" if ln else "-",
                  f"{np.mean(cl):.4f}" if cl else "-", f"{np.mean(one):.3f}" if one else "-",
                  f"{np.mean(both):.3f}" if both else "-"]
        row.update(lat_median=float(np.median(lat)), lat_p95=float(np.percentile(lat, 95)),
                   len_mean=float(np.mean(ln)) if ln else None, clear_mean=float(np.mean(cl)) if cl else None,
                   both_in_call=float(np.mean(one)) if one else None,
                   both_across_repeats=float(np.mean(both)) if both else None)
        summary[name] = row
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines, summary


def stage_report(a):
    plan = json.loads((Path(a.out) / "frozen_plan.json").read_text())
    out = ["# P3 결과표", "",
           "성공 = 공통 검사기(관절 한계, 전체 링크 충돌 구와 장애물 여유 1 cm, 바닥, 자기충돌, 0.02 rad 조밀 검사)를 통과한 경로를 반환.",
           "괄호는 학습 시드 최소~최대, 대괄호는 장면 단위 bootstrap 95% 구간. RRT는 시드 대신 반복만 있다.",
           "기한 없음: 모델은 한 번 호출 결과, RRT는 최대 1,000 ms·8회 재시도 안의 결과.",
           "한 호출 두 방식: 두 방식 모두 가능한 장면에서 한 번 호출의 유효 후보에 over·near가 모두 있는 비율.",
           "반복 간 두 방식: 같은 장면을 반복 호출했을 때 선택 경로가 두 방식을 모두 보인 비율.", ""]
    res = {}
    for split, fn in (("val", "val_records.jsonl.gz"), ("test", "test_records.jsonl.gz"),
                      ("ood_test", "ood_test_records.jsonl.gz")):
        p = Path(a.out) / fn
        if not p.exists():
            continue
        recs = read_records(p)
        names = list(dict.fromkeys(r["cfg"] for r in recs))
        ids = sorted({r["scene_id"] for r in recs})
        W = boot_weights(len(ids), **BOOT)
        lines, summ = table(recs, names, ids, W, f"{split} ({len(ids)}장면)", plan["budgets_ms"])
        out += lines + [""]
        res[split] = summ
    (Path(a.out) / "p3_tables.md").write_text("\n".join(out))
    (Path(a.out) / "p3_summary.json").write_text(json.dumps(res, indent=1, default=str))
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", required=True)
    ap.add_argument("--data", default="../data/p3")
    ap.add_argument("--runs", default="../runs/p3")
    ap.add_argument("--self-matrix", default="../runs/p3_probe/self_matrix.json")
    ap.add_argument("--out", default="results/p3")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--plan-sha", default=None)
    ap.add_argument("--smoke", action="store_true", help="코드 점검: val 8장면, 반복 1회")
    a = ap.parse_args()
    if a.smoke:
        global VAL_LIMIT, VAL_REPEATS
        VAL_LIMIT, VAL_REPEATS = 8, 1
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for st in a.stage:
        print(f"== {st}", flush=True)
        dict(select=stage_select, val=stage_val, freeze=stage_freeze, test=stage_test, report=stage_report)[st](a)


if __name__ == "__main__":
    main()
