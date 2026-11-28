"""실험 스크립트 공통 도구: 환경 기록, 구성별 평가 집계, 시범 복원 시험."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from replan2d.data import z_to_path  # noqa: E402
from replan2d.diffusion import q_sample, sample_ddpm  # noqa: E402
from replan2d.evaluate import generate_candidates, judge_scene  # noqa: E402
from replan2d.geometry import check_path, route_side  # noqa: E402
from replan2d.planner import plan_geometric  # noqa: E402


def git_rev() -> str:
    """저장소의 짧은 커밋 해시. git이 없으면 REPLAN2D_REV 환경 변수, 그것도 없으면 unknown."""
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("REPLAN2D_REV", "unknown")


def env_info(device: str) -> dict:
    """실행 환경(파이썬, torch, GPU, 드라이버, CPU 스레드)을 기록용 dict로 돌려준다."""
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": device,
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = torch.device(device).index or 0
        prop = torch.cuda.get_device_properties(idx)
        info.update(gpu_name=prop.name, gpu_vram_gb=round(prop.total_memory / 2**30, 1),
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        try:
            info["nvidia_driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", str(idx)],
                text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            info["nvidia_driver"] = "unknown"
    return info


def planner_lengths(scenes) -> list:
    """장면마다 기하 계획기의 경로 길이. 실패하면 None."""
    out = []
    for s in scenes:
        res = plan_geometric(np.array(s.hand_xy), np.array(s.goal_xy), np.array(s.obstacle_after))
        out.append(float(res.length) if res.success else None)
    return out


def _rate(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def evaluate_config(kind, model, scenes, K, *, sampler="ddpm", S=64, sched=None, repeats=1,
                    device="cpu", eval_seed=0, planner_len=None, return_last=False):
    """한 구성(모델, 샘플러, S, K)을 repeats번 생성·판정해 반복 평균을 낸다.

    성공률은 반복마다 장면 평균을 낸 뒤 반복에 대해 평균한다(장면 수가 같으므로
    장면별 반복 평균의 장면 평균과 같다). 후보·반복을 독립 장면처럼 합치지 않는다.
    """
    types = sorted({s.scene_type for s in scenes})
    rep = []
    tags, sides = {}, {}
    last = None
    for r in range(repeats):
        paths = generate_candidates(kind, model, scenes, K, sampler=sampler, S=S, sched=sched,
                                    eval_seed=eval_seed, repeat=r, device=device)
        results = [judge_scene(s, p) for s, p in zip(scenes, paths)]
        last = (paths, results)
        row = {
            "success": _rate(x["success"] for x in results),
            "cand_valid": _rate(v for x in results for v in x["cand_valid"]),
            "both_covered": _rate(x["both_sides_covered"] for x in results if x["scene_type"] == "both"),
            "same_side_repeat": _rate(x["same_side_repeat"] for x in results),
            "success_by_type": {t: _rate(x["success"] for x in results if x["scene_type"] == t)
                                for t in types},
            "cand_valid_by_type": {t: _rate(v for x in results if x["scene_type"] == t
                                            for v in x["cand_valid"]) for t in types},
        }
        if planner_len is not None:
            ratio = [x["selected_length"] / L for x, L in zip(results, planner_len)
                     if x["success"] and L]
            row["length_ratio_mean"] = _rate(ratio)
        for x in results:
            for tg in x["cand_tags"]:
                for t in tg:
                    tags[t] = tags.get(t, 0) + 1
            for sd in x["cand_side"]:
                sides[sd] = sides.get(sd, 0) + 1
        rep.append(row)

    def avg(key):
        vals = [x[key] for x in rep if x.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    out = {
        "kind": kind, "sampler": sampler if kind == "ddpm" else None,
        "S": S if kind == "ddpm" else None, "K": K, "repeats": repeats, "n_scenes": len(scenes),
        "success_rate": avg("success"), "success_by_repeat": [x["success"] for x in rep],
        "candidate_valid_rate": avg("cand_valid"),
        "both_sides_covered_rate": avg("both_covered"),
        "same_side_repeat_rate": avg("same_side_repeat"),
        "length_ratio_mean": avg("length_ratio_mean"),
        "success_by_type": {t: float(np.mean([x["success_by_type"][t] for x in rep])) for t in types},
        "candidate_valid_by_type": {t: float(np.mean([x["cand_valid_by_type"][t] for x in rep]))
                                    for t in types},
        "n_candidates": len(scenes) * K * repeats,
        "tag_counts": dict(sorted(tags.items())), "cand_side_counts": dict(sorted(sides.items())),
    }
    return (out, last) if return_last else out


@torch.no_grad()
def restore_test(model, sched, demo_set, t_values, n_draws, device, seed=777):
    """시범에 t단계 노이즈를 넣고 같은 단계에서 역확산해 복원한다(정답을 쓴 복원).

    순수 생성과 구분해 기록한다. t는 1..T, 코드 인덱스는 t - 1.
    반환: t마다 유효율, 원래 시범과 같은 쪽으로 돌아온 비율, 원래 경로와의 RMSE(작업 영역 단위).
    """
    cond, z0, _ = demo_set.all_pairs()
    D = demo_set.z.shape[1]
    scenes = demo_set.scenes
    rows = []
    for t in t_values:
        g = torch.Generator().manual_seed(seed * 1000 + t)
        valid, same, rmse = [], [], []
        for _ in range(n_draws):
            eps = torch.randn(z0.shape, generator=g)
            noise = torch.randn((sched.T,) + tuple(z0.shape), generator=g)
            t_idx = torch.full((len(z0),), t - 1, dtype=torch.long)
            zt = q_sample(z0, t_idx, eps, sched)
            zr = sample_ddpm(model, cond.to(device), zt.to(device), noise.to(device), sched,
                             start_idx=t - 1).cpu().numpy().astype(np.float64)
            for p in range(len(z0)):
                sc = scenes[p // D]
                orig = z_to_path(z0[p].numpy().astype(np.float64), sc.hand_xy, sc.goal_xy)
                path = z_to_path(zr[p], sc.hand_xy, sc.goal_xy)
                if not np.all(np.isfinite(path)):
                    valid.append(False)
                    same.append(False)
                    continue
                chk = check_path(path, sc.obstacle_after, sc.hand_xy, sc.goal_xy)
                valid.append(bool(chk.valid))
                same.append(route_side(path, sc.obstacle_after) == route_side(orig, sc.obstacle_after))
                rmse.append(float(np.sqrt(np.mean((path - orig) ** 2))))
        rows.append({"t": t, "n": len(valid), "valid_rate": float(np.mean(valid)),
                     "same_side_rate": float(np.mean(same)),
                     "rmse_mean": float(np.mean(rmse)) if rmse else None})
    return rows


@torch.no_grad()
def loss_by_t(model, demo_set, sched, device, draws=8, seed=4242) -> list:
    """확산 단계마다 노이즈 예측 MSE를 따로 잰다(t = 1..T 순서, 길이 T).

    학습 손실은 모든 t의 평균이라 어느 단계가 어려운지 보이지 않는다. 여기서는 t를 고정하고
    모든 시범에 새 노이즈를 draws번 넣어 평균한다.
    """
    cond, z, _ = demo_set.all_pairs()
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(sched.T):
        t_idx = torch.full((len(z),), i, dtype=torch.long)
        vals = []
        for _ in range(draws):
            eps = torch.randn(z.shape, generator=g)        # (쌍 수, 28) 정답 노이즈
            zt = q_sample(z, t_idx, eps, sched)            # (쌍 수, 28) 오염된 경로
            pred = model(zt.to(device), t_idx.to(device), cond.to(device)).cpu()
            vals.append(float((pred - eps).square().mean()))
        out.append(float(np.mean(vals)))
    return out


def read_jsonl(path) -> list:
    """JSONL 파일을 dict 리스트로 읽는다. 파일이 없으면 빈 리스트."""
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
