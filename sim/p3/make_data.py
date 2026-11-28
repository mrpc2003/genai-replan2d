"""P3 데이터 생성(병렬). 사용:
bash sim/isaac_python.sh sim/p3/make_data.py --out ../data/p3 --self-matrix <json> --n-train 20000 --n-val 400 --n-test 400 --workers 24
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# spawn은 isaac_python.sh의 로더 설정 없이 kit python을 직접 띄워 lula 임포트가 실패한다. 부모에서 CUDA를 쓰지 않으므로 fork를 쓴다.
SPLIT_SEEDS = {"train": 1000, "val": 2000, "test": 3000, "ood_test": 4000, "ood_pilot": 4900}


def _worker(args):
    split, wid, n_target, self_matrix = args
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import env
    import scenes
    arm = env.Arm(self_matrix, device="cpu")
    rng = np.random.default_rng([SPLIT_SEEDS[split], wid])
    ranges = scenes.OOD_RANGES if split.startswith("ood") else scenes.RANGES
    out, reasons = [], Counter()
    while len(out) < n_target:
        s, why = scenes.make_scene(arm, rng, ranges=ranges)
        reasons[why] += 1
        if s is not None:
            out.append(s)
    return out, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--self-matrix", required=True)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--n-ood-test", type=int, default=0)
    ap.add_argument("--n-ood-pilot", type=int, default=0, help="OOD 생성 가능성 점검용(모델 평가에 쓰지 않음)")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    import numpy as np
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(self_matrix=a.self_matrix, splits={})
    plan = (("val", a.n_val), ("test", a.n_test), ("train", a.n_train), ("ood_test", a.n_ood_test),
            ("ood_pilot", a.n_ood_pilot))
    for split, n in plan:
        if n <= 0:
            continue
        t0 = time.time()
        per = [n // a.workers + (1 if i < n % a.workers else 0) for i in range(a.workers)]
        with mp.get_context("fork").Pool(a.workers) as pool:
            res = pool.map(_worker, [(split, i, k, a.self_matrix) for i, k in enumerate(per) if k > 0])
        sc = [s for r, _ in res for s in r]
        reasons = Counter()
        for _, r in res:
            reasons.update(r)
        modes = ("over", "near")
        demo = np.full((len(sc), 2, 16, 7), np.nan)
        has = np.zeros((len(sc), 2), dtype=bool)
        clr = np.full((len(sc), 2), np.nan)
        lad = np.full((len(sc), 2), np.nan)
        for i, s in enumerate(sc):
            for j, m in enumerate(modes):
                if m in s["demos"]:
                    demo[i, j] = s["demos"][m]["W"]
                    has[i, j] = True
                    clr[i, j] = s["demos"][m]["min_clear"]
                    lad[i, j] = s["demos"][m]["clear_ladder"]
        np.savez_compressed(out / f"{split}.npz", start=np.stack([s["start"] for s in sc]),
                            goal=np.stack([s["goal"] for s in sc]), box=np.stack([s["box"] for s in sc]),
                            qs=np.stack([s["qs"] for s in sc]), qg=np.stack([s["qg"] for s in sc]),
                            kind=np.array([s["kind"] for s in sc]), demo=demo, has=has, demo_clear=clr,
                            demo_ladder=lad, scene_id=np.array([f"{split}_{i:05d}" for i in range(len(sc))]))
        kinds = Counter(s["kind"] for s in sc)
        manifest["splits"][split] = dict(n=len(sc), kinds=dict(kinds), reject=dict(reasons),
                                         seconds=round(time.time() - t0, 1),
                                         demo_ladder={m: dict(Counter(lad[has[:, j], j].round(2).tolist()))
                                                      for j, m in enumerate(modes)})
        print(split, json.dumps(manifest["splits"][split], ensure_ascii=False), flush=True)
    base = any(n > 0 for sp, n in plan if not sp.startswith("ood"))
    name = "manifest.json" if base else "manifest_" + "_".join(sp for sp, n in plan if n > 0) + ".json"
    (out / name).write_text(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
