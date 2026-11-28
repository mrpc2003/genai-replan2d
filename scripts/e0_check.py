"""E0: 수작업 12장면과 경계 사례의 판정을 기록하고 그림을 만든다.

사용법: python scripts/e0_check.py --out results/e0
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import exact_ref as X  # noqa: E402
from handmade_scenes import BOUNDARY, HANDMADE, OBS_B  # noqa: E402

from replan2d import demos as D  # noqa: E402
from replan2d import geometry as G  # noqa: E402
from replan2d import planner as P  # noqa: E402
from replan2d import scene as S  # noqa: E402


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def run_handmade():
    rows, scenes = [], []
    for h in HANDMADE:
        hand, goal, obs = np.array(h["hand"]), np.array(h["goal"]), np.array(h["obs"])
        sc = S.make_scene(hand, goal, obs, scene_id=h["id"], split="handmade", scene_type="handmade")
        gap_up, gap_down = G.corridor_gaps(obs)
        res = P.plan_geometric(hand, goal, obs)
        demos = D.make_demos(sc)
        demo_ok = [bool(X.path_valid_exact(d.path_16, obs)) for d in demos]
        counts = {}
        for d in demos:
            counts[d.route_side] = counts.get(d.route_side, 0) + 1
        checks = {
            "nominal_blocked": sc.nominal_blocked is h["nominal_blocked"],
            "nominal_blocked_exact": (not X.path_valid_exact(sc.nominal_path, obs)) is h["nominal_blocked"],
            "gap_up": abs(gap_up - h["gap_up"]) < 1e-9,
            "gap_down": abs(gap_down - h["gap_down"]) < 1e-9,
            "feasible_sides": sc.feasible_sides == h["feasible"],
            "plan_success": res.success is h["plan_success"],
            "plan_side": res.side in h["plan_sides"],
            "plan_valid_exact": (not res.success) or X.path_valid_exact(res.path_16, obs),
            "demo_counts": counts == h["n_demos"],
            "demos_valid_exact": all(demo_ok),
        }
        rows.append({
            "id": h["id"], "note": h["note"],
            "hand": list(h["hand"]), "goal": list(h["goal"]), "obstacle": list(h["obs"]),
            "expected": {k: (sorted(v) if isinstance(v, set) else v) for k, v in h.items()
                         if k in ("nominal_blocked", "gap_up", "gap_down", "feasible", "plan_success", "plan_sides", "n_demos")},
            "actual": {
                "nominal_blocked": sc.nominal_blocked, "gap_up": gap_up, "gap_down": gap_down,
                "feasible": sc.feasible_sides, "plan_success": res.success, "plan_side": res.side,
                "plan_length": None if not res.success else res.length,
                "plan_vertices": None if not res.success else np.asarray(res.vertices).tolist(),
                "n_demos": counts,
                "demo_margins": [d.teacher_margin for d in demos],
                "demo_lengths": [d.length for d in demos],
                "demo_min_clearance": [d.min_clearance for d in demos],
            },
            "checks": checks, "pass": all(checks.values()),
        })
        scenes.append((h, sc, res, demos))
    return rows, scenes


def run_boundary():
    rows = []
    for b in BOUNDARY:
        path = np.array(b["path"], dtype=float)
        chk = G.check_path(path, OBS_B, n_points=None)
        exact = X.path_valid_exact(b["path"], OBS_B)
        rows.append({
            "id": b["id"], "note": b["note"], "expected_valid": b["valid"],
            "actual_valid": chk.valid, "reasons": list(chk.reasons), "exact_valid": exact,
            "pass": chk.valid is b["valid"] and exact is b["valid"],
        })
    return rows


def draw(scenes, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from replan2d import viz

    fig, axes = plt.subplots(3, 4, figsize=(16, 12.6))
    for ax, (h, sc, res, demos) in zip(axes.ravel(), scenes):
        paths, labels, colors = [], [], []
        for d in demos:
            paths.append(np.array(d.path_16))
            labels.append(None)
            colors.append("#1f77b4" if d.route_side == "up" else "#2ca02c")
        if res.success:
            paths.append(np.asarray(res.path_16))
            labels.append("planner")
            colors.append("#d62728")
        title = f"{h['id']}  feasible={'/'.join(sc.feasible_sides) or 'none'}  nominal={'blocked' if sc.nominal_blocked else 'valid'}"
        viz.plot_scene(ax, sc, paths=paths, labels=labels, colors=colors, title=title)
    fig.suptitle("E0 hand-made scenes: demos (blue = up, green = down), geometric planner (red), nominal path (gray dashed)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    hand_rows, scenes = run_handmade()
    bnd_rows = run_boundary()
    report = {
        "experiment": "E0",
        "code_rev": git_rev(),
        "env": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "handmade": hand_rows,
        "boundary": bnd_rows,
        "summary": {
            "handmade_pass": sum(r["pass"] for r in hand_rows), "handmade_total": len(hand_rows),
            "boundary_pass": sum(r["pass"] for r in bnd_rows), "boundary_total": len(bnd_rows),
        },
        "seconds": round(time.time() - t0, 3),
    }
    with open(os.path.join(args.out, "e0_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
        f.write("\n")
    draw(scenes, os.path.join(args.out, "e0_handmade.png"))
    print(json.dumps(report["summary"], ensure_ascii=False))
    for r in hand_rows + bnd_rows:
        if not r["pass"]:
            print("FAIL", r["id"], r.get("checks", r))
    return 0 if all(r["pass"] for r in hand_rows + bnd_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
