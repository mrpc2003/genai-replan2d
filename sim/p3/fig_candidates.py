"""그림용 후보 재생성: test 호출(시드 11, 반복 0)과 같은 난수로 후보 전체와 손끝 궤적을 만든다.

선택 후보가 test_paths에 저장된 경로와 같은지 확인해 재현성을 검사한다. SimulationApp은 띄우지 않는다.
사용: bash sim/isaac_python.sh sim/p3/fig_candidates.py --scenes test:test_00012 ood_test:ood_test_00007 --out results/p3/fig_candidates.json
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import env  # noqa: E402
import p3data  # noqa: E402
import p3eval  # noqa: E402
from p3_exp import SEEDS, cfg_from_id, load_models, scenes_of  # noqa: E402
from replan2d.diffusion import cosine_schedule  # noqa: E402


def ee_trace(arm, P, step=0.04):
    """관절 공간 선분을 step rad 간격으로 나눠 손끝 위치를 구한다(RRT처럼 경유점이 적은 경로도 촘촘히 그린다)."""
    P = np.asarray(P, dtype=float)
    parts = []
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.abs(b - a).max() / step)))
        t = np.arange(n) / n
        parts.append((1 - t[:, None]) * a + t[:, None] * b)
    Q = np.concatenate(parts + [P[-1:]])
    return arm.fk.ee(torch.as_tensor(Q, device=arm.device, dtype=torch.float64)).cpu().numpy().round(5).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--cfgs", nargs="+", default=["ddpm-ddim8-K8", "twohead", "single"])
    ap.add_argument("--plan", default="results/p3/frozen_plan.json")
    ap.add_argument("--data", default="../data/p3")
    ap.add_argument("--runs", default="../runs/p3")
    ap.add_argument("--res", default="results/p3")
    ap.add_argument("--self-matrix", default="../runs/p3_probe/self_matrix.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    dev = torch.device("cuda:0")
    arm = env.Arm(a.self_matrix, device=dev)
    models = load_models(a.runs, {k: v["update"] for k, v in plan["checkpoints"].items()}, dev)
    sched = cosine_schedule(64)
    out = []
    for spec in a.scenes:
        split, sid = spec.split(":")
        ds = p3data.P3Set(Path(a.data) / f"{split}.npz", arm)
        sc = [s for s in scenes_of(ds) if s["scene_id"] == sid][0]
        saved = {}
        with gzip.open(Path(a.res) / f"{split}_paths.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["scene_id"] == sid:
                    saved[r["cfg"]] = r["path"]
        row = dict(split=split, scene_id=sid, kind=sc["kind"], box=np.asarray(sc["box"]).tolist(),
                   start_ee=arm.ee(sc["qs"]).tolist(), goal_ee=arm.ee(sc["qg"]).tolist(), qs=list(sc["qs"]),
                   qg=list(sc["qg"]), methods={})
        for name in a.cfgs:
            c = cfg_from_id(name)
            pl = p3eval.ModelPlanner(arm, c["kind"], models[(c["kind"], SEEDS[0])][0], sched, K=c["K"],
                                     sampler=c["sampler"] or "ddpm", S=c["S"] or 64,
                                     eval_seed=plan["test_eval_seed"], dev=dev)
            rec, P = pl.plan(sc, repeat=0)
            cond = torch.as_tensor(p3data.cond_of(arm, sc["qs"], sc["qg"], sc["box"])[None], device=dev)
            start = step = None
            if c["kind"] == "ddpm":
                nz = [p3eval.cand_noise(plan["test_eval_seed"], sid, k) for k in range(c["K"])]
                start = torch.as_tensor(np.stack([x for x, _ in nz]), device=dev)
                step = torch.as_tensor(np.stack([y for _, y in nz], axis=1), device=dev)
            z = p3eval.generate_z(c["kind"], pl.model, cond, c["K"], sampler=pl.sampler, S=pl.S, sched=sched,
                                  start=start, step_noise=step)
            W = p3data.z_to_paths_t(arm, z[0], sc["qs"], sc["qg"]).cpu().numpy()
            same = None
            if name in saved and P is not None:
                same = float(np.abs(np.asarray(saved[name]) - P).max())
            row["methods"][name] = dict(
                selected=rec.get("selected"), success=rec["success"], cand_mode=rec.get("cand_mode"),
                cand_valid=rec.get("cand_valid"), saved_path_maxdiff=same,
                traces=[ee_trace(arm, w) for w in W], paths=W.round(6).tolist())
        if "rrt" in saved:
            row["methods"]["rrt"] = dict(success=True, traces=[ee_trace(arm, saved["rrt"])], paths=[saved["rrt"]],
                                         selected=0, cand_valid=[True])
        out.append(row)
        print(sid, {k: (v.get("success"), v.get("saved_path_maxdiff"), v.get("cand_valid")) for k, v in
                    row["methods"].items()}, flush=True)
    Path(a.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
