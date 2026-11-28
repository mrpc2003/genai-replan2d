"""그림 1 (b)~(d)에 쓸 OOD test 장면을 test 기록에서 규칙으로 고른다(사람이 고르지 않는다).

규칙(v1 장면 ood_test_00485가 v1 기록에서 이 규칙을 만족하는 유일한 장면이었다):
두 방식 모두 가능한 장면, 시드 11·반복 0에서 대표 Diffusion 구성이 성공하고 유효 후보에 over·near가 모두 있으며,
두 후보 MLP는 실패, RRT는 성공. 여럿이면 scene_id가 가장 앞선 것. 없으면 두 후보 MLP 조건을 빼고 다시 찾는다.
사용: python scripts/p3_pick_fig_scene.py results/p3v2
"""
import gzip
import json
import sys
from pathlib import Path

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results/p3")
plan = json.loads((RES / "frozen_plan.json").read_text())
MAIN = plan["budget_mapping"]["100"]["cfg"]
by = {}
with gzip.open(RES / "ood_test_records.jsonl.gz", "rt") as f:
    for line in f:
        r = json.loads(line)
        if r["repeat"] == 0 and r["seed"] in (11, None):
            by[(r["cfg"], r["scene_id"])] = r


def hits(need_twohead_fail):
    out = []
    for (c, s), r in by.items():
        if c != MAIN or r["scene_kind"] != "both" or not r["success"]:
            continue
        if not set(r.get("valid_modes") or []) >= {"over", "near"} or not by[("rrt", s)]["success"]:
            continue
        if need_twohead_fail and by[("twohead", s)]["success"]:
            continue
        out.append(s)
    return sorted(out)


h = hits(True)
rule = "strict"
if not h:
    h, rule = hits(False), "no_twohead_condition"
res = dict(main_cfg=MAIN, rule=rule, n_match=len(h), matches=h[:20], scene=h[0] if h else None)
(RES / "fig_scene.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
