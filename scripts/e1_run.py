"""E1 학습 점검: 소수 장면 과적합, 파일럿 학습, 추론 구성 미리 보기, 지연 추정.

사용법(서버):
    python scripts/e1_run.py --data ../data --runs ../runs/e1 --out results/e1 --device cuda:0

단계는 --stages로 고른다(overfit, pilot, preview, timing). 단계마다 results/e1/<단계>.json을 쓴다.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from exp_common import (env_info, evaluate_config, git_rev, loss_by_t, planner_lengths,
                        read_jsonl, restore_test)
from replan2d.data import DemoSet, load_split
from replan2d.diffusion import cosine_schedule
from replan2d.evaluate import generate_candidates, judge_scene
from replan2d.geometry import check_path
from replan2d.planner import plan_geometric
from replan2d.train import TrainConfig, load_checkpoint, train

KINDS = ("ddpm", "single", "twohead")
# 모델별 기본 후보 수. 단일 MLP는 1개, 두 후보 MLP는 2개만 낼 수 있다
DEFAULT_K = {"ddpm": 2, "single": 1, "twohead": 2}
# 파일럿 장면 순서: 양쪽 0~99, 그 뒤 (up 0, down 0, up 1, down 1, ...)
OVERFIT_IDX = [0, 1, 2, 3, 100, 101, 102, 103]
SAMPLERS = (("ddpm", 64), ("ddim", 32), ("ddim", 16), ("ddim", 8))
RESTORE_T = (1, 8, 16, 24, 32, 40, 48, 56, 64)


def _train_fresh(cfg, train_set, out, device, val_set):
    """이전 실행의 로그를 지우고 학습한다(로그가 이어 붙는 것을 막는다)."""
    out = Path(out)
    for name in ("train_log.jsonl", "val_log.jsonl"):
        (out / name).unlink(missing_ok=True)
    return train(cfg, train_set, out, device, val_set)


def _repeats(kind, n):
    """결정적인 MLP는 반복해도 같은 경로가 나오므로 1번만 평가한다."""
    return n if kind == "ddpm" else 1


def stage_overfit(args, sched):
    """8장면(시범 32개)만으로 학습해 손실이 줄고 순수 노이즈에서 유효 경로가 나오는지 본다.

    체크포인트마다 같은 8장면에서 생성해 손실 감소와 유효 경로 생성이 함께 가는지 기록한다.
    """
    full = DemoSet(*load_split(Path(args.data) / "pilot"))
    sub = full.subset(OVERFIT_IDX)
    plen = planner_lengths(sub.scenes)
    report = {"scene_ids": [s.scene_id for s in sub.scenes],
              "scene_types": [s.scene_type for s in sub.scenes],
              "updates": args.overfit_updates, "ckpt_every": args.ckpt_every, "models": {}}
    for kind in KINDS:
        out = Path(args.runs) / "overfit" / kind
        cfg = TrainConfig(kind, seed=11, updates=args.overfit_updates, log_every=50,
                          ckpt_every=args.ckpt_every)
        summary = _train_fresh(cfg, sub, out, args.device, None)
        K = 4 if kind == "ddpm" else DEFAULT_K[kind]
        curve = []
        for upd in range(args.ckpt_every, args.overfit_updates + 1, args.ckpt_every):
            model, _ = load_checkpoint(out / f"ckpt_{upd:06d}.pt", args.device)
            ev = evaluate_config(kind, model, sub.scenes, K, sampler="ddpm", S=64, sched=sched,
                                 repeats=_repeats(kind, 5), device=args.device, planner_len=plen)
            curve.append({"update": upd, "pure": ev})
        item = {"summary": summary, "K": K, "train_log": read_jsonl(out / "train_log.jsonl"),
                "curve": curve}
        if kind == "ddpm":
            item["loss_by_t"] = loss_by_t(model, sub, sched, args.device)
            item["restore"] = restore_test(model, sched, sub, RESTORE_T, 5, args.device)
        report["models"][kind] = item
        log = item["train_log"]
        marks = [c for c in curve if c["update"] in (args.ckpt_every, 3000, 5000, args.overfit_updates)]
        print(f"[overfit] {kind}: loss {log[0]['loss']:.4f} -> {log[-1]['loss']:.5f}; " + "; ".join(
            f"@{c['update']} success {c['pure']['success_rate']:.3f} "
            f"valid {c['pure']['candidate_valid_rate']:.3f}" for c in marks), flush=True)
    return report


def _baselines(scenes):
    """학습 없는 두 기준: 재계획 없음(기존 경로가 무효면 정지)과 기하 계획기."""
    no_replan, planner_ok, lengths = [], [], []
    for s in scenes:
        nominal = check_path(np.array(s.nominal_path), s.obstacle_after, s.hand_xy, s.goal_xy)
        no_replan.append(bool(nominal.valid))
        res = plan_geometric(np.array(s.hand_xy), np.array(s.goal_xy), np.array(s.obstacle_after))
        ok = bool(res.success) and bool(
            check_path(res.path_16, s.obstacle_after, s.hand_xy, s.goal_xy).valid)
        planner_ok.append(ok)
        if ok:
            lengths.append(float(res.length))
    return {"n_scenes": len(scenes), "no_replan_success_rate": float(np.mean(no_replan)),
            "planner_success_rate": float(np.mean(planner_ok)),
            "planner_length_mean": float(np.mean(lengths)) if lengths else None}


def stage_pilot(args, sched):
    """파일럿 200장면으로 세 모델을 학습하고 체크포인트마다 pilot_val에서 생성 결과를 잰다."""
    train_set = DemoSet(*load_split(Path(args.data) / "pilot"))
    val_set = DemoSet(*load_split(Path(args.data) / "pilot_val"))
    plen_val, plen_tr = planner_lengths(val_set.scenes), planner_lengths(train_set.scenes)
    report = {"updates": args.pilot_updates, "ckpt_every": args.ckpt_every,
              "n_train_scenes": len(train_set.scenes), "n_val_scenes": len(val_set.scenes),
              "baselines_val": _baselines(val_set.scenes), "models": {}}
    for kind in KINDS:
        out = Path(args.runs) / "pilot" / kind
        cfg = TrainConfig(kind, seed=11, updates=args.pilot_updates, log_every=50,
                          ckpt_every=args.ckpt_every)
        summary = _train_fresh(cfg, train_set, out, args.device, val_set)
        K = DEFAULT_K[kind]
        curve = []
        for upd in range(args.ckpt_every, args.pilot_updates + 1, args.ckpt_every):
            model, _ = load_checkpoint(out / f"ckpt_{upd:06d}.pt", args.device)
            val = evaluate_config(kind, model, val_set.scenes, K, sampler="ddpm", S=64, sched=sched,
                                  repeats=_repeats(kind, 3), device=args.device, planner_len=plen_val)
            tr = evaluate_config(kind, model, train_set.scenes, K, sampler="ddpm", S=64, sched=sched,
                                 repeats=1, device=args.device, planner_len=plen_tr)
            curve.append({"update": upd, "val": val, "train": tr})
        val_log = [{k: v for k, v in row.items() if k != "loss_by_t"}
                   for row in read_jsonl(out / "val_log.jsonl")]
        item = {"summary": summary, "K": K, "train_log": read_jsonl(out / "train_log.jsonl"),
                "val_log": val_log, "curve": curve}
        if kind == "ddpm":
            item["loss_by_t"] = {}
            for upd in sorted({min(5000, args.pilot_updates), args.pilot_updates}):
                model, _ = load_checkpoint(out / f"ckpt_{upd:06d}.pt", args.device)
                item["loss_by_t"][str(upd)] = loss_by_t(model, val_set, sched, args.device)
                item.setdefault("restore", {})[str(upd)] = restore_test(
                    model, sched, val_set, RESTORE_T, 2, args.device)
        report["models"][kind] = item
        for row in curve:
            if row["update"] % 5000 == 0 or row["update"] == args.ckpt_every:
                print(f"[pilot] {kind} @{row['update']}: val success {row['val']['success_rate']:.3f}, "
                      f"cand valid {row['val']['candidate_valid_rate']:.3f}, "
                      f"train success {row['train']['success_rate']:.3f}", flush=True)
    return report


def stage_preview(args, sched):
    """pilot_val에서 추론 구성 12개(샘플러·단계 4 × 후보 수 3)를 미리 본다. 구성 선택은 E3에서 한다."""
    val_set = DemoSet(*load_split(Path(args.data) / "pilot_val"))
    plen = planner_lengths(val_set.scenes)
    report = {"n_scenes": len(val_set.scenes), "repeats": 3, "checkpoints": {}}
    for upd in args.preview_updates:
        path = Path(args.runs) / "pilot" / "ddpm" / f"ckpt_{upd:06d}.pt"
        if not path.exists():
            continue
        model, _ = load_checkpoint(path, args.device)
        rows = []
        for sampler, S in SAMPLERS:
            for K in (1, 2, 4):
                ev = evaluate_config("ddpm", model, val_set.scenes, K, sampler=sampler, S=S, sched=sched,
                                     repeats=3, device=args.device, planner_len=plen)
                rows.append(ev)
                print(f"[preview] @{upd} {sampler}{S} K={K}: success {ev['success_rate']:.3f}, "
                      f"cand valid {ev['candidate_valid_rate']:.3f}", flush=True)
        report["checkpoints"][str(upd)] = rows
    return report


def _time_calls(fn, scenes, device, warmup=5):
    """장면 하나씩 호출해 전체 시간(ms)을 잰다. 처음 warmup번은 버린다."""
    for s in scenes[:warmup]:
        fn(s)
    times = []
    for s in scenes:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(s)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "mean_ms": float(np.mean(times)), "n_calls": len(times)}


def stage_timing(args, sched):
    """파일럿 앞 50장면에서 단일 장면 호출 지연을 대략 잰다(난수 준비·생성·검사·선택 포함).

    E3의 정식 측정을 설계하기 위한 추정이다. 다른 GPU 작업이 없는지 확인하지 않은 값이다.
    """
    scenes = load_split(Path(args.data) / "pilot")[0][:50]
    upd = args.preview_updates[0]
    report = {"n_scenes": len(scenes), "checkpoint_update": upd, "devices": {}}

    def planner_call(s):
        res = plan_geometric(np.array(s.hand_xy), np.array(s.goal_xy), np.array(s.obstacle_after))
        if res.success:
            check_path(res.path_16, s.obstacle_after, s.hand_xy, s.goal_xy)

    report["planner_cpu"] = _time_calls(planner_call, scenes, "cpu")
    for device in dict.fromkeys([args.device, "cpu"]):
        if device == "cpu":
            torch.set_num_threads(1)
        rows = []
        for kind in KINDS:
            model, _ = load_checkpoint(Path(args.runs) / "pilot" / kind / f"ckpt_{upd:06d}.pt", device)
            configs = ([(s, S, K) for s, S in SAMPLERS for K in (1, 2, 4)] if kind == "ddpm"
                       else [("ddpm", 64, DEFAULT_K[kind])])
            for sampler, S, K in configs:
                def call(s, kind=kind, model=model, sampler=sampler, S=S, K=K):
                    paths = generate_candidates(kind, model, [s], K, sampler=sampler, S=S, sched=sched,
                                                eval_seed=0, repeat=0, device=device)
                    judge_scene(s, paths[0])
                row = {"kind": kind, "sampler": sampler if kind == "ddpm" else None,
                       "S": S if kind == "ddpm" else None, "K": K}
                row.update(_time_calls(call, scenes, device))
                rows.append(row)
        report["devices"][device] = {"torch_threads": torch.get_num_threads(), "rows": rows}
        for row in rows:
            print(f"[timing] {device} {row['kind']} {row['sampler']} S={row['S']} K={row['K']}: "
                  f"p50 {row['p50_ms']:.2f} ms, p95 {row['p95_ms']:.2f} ms", flush=True)
    return report


STAGES = {"overfit": stage_overfit, "pilot": stage_pilot, "preview": stage_preview,
          "timing": stage_timing}


def main():
    """선택한 단계를 차례로 실행하고 단계별 JSON을 저장한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    parser.add_argument("--overfit-updates", type=int, default=20000)
    parser.add_argument("--pilot-updates", type=int, default=20000)
    parser.add_argument("--ckpt-every", type=int, default=500)
    parser.add_argument("--preview-updates", type=int, nargs="+", default=[5000, 20000])
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sched = cosine_schedule(64)
    manifest = json.loads((Path(args.data) / "manifest.json").read_text(encoding="utf-8"))
    for name in args.stages:
        started = time.perf_counter()
        report = STAGES[name](args, sched)
        report.update(stage=name, code_rev=git_rev(), env=env_info(args.device),
                      seconds=round(time.perf_counter() - started, 1),
                      data_sha256={k: manifest[k]["sha256"] for k in ("pilot", "pilot_val")
                                   if k in manifest})
        (out / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8")
        print(f"[{name}] done in {report['seconds']} s -> {out / (name + '.json')}", flush=True)


if __name__ == "__main__":
    main()
