"""P3 test 분석: 대응 차이, ID→OOD 변화, 장면 유형별 성공률, RRT 재시도, 실패 태그.

동결 계획과 test 기록을 읽기만 한다(재실행 없음). 맥에서도 돈다(numpy만 필요).
사용: python scripts/p3_analysis.py results/p3
"""
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results/p3")
PLAN = json.loads((RES / "frozen_plan.json").read_text())
BOOT = PLAN["bootstrap"]
MAIN = PLAN["budget_mapping"]["100"]["cfg"]
SPLITS = PLAN["test_splits"]


def load(split):
    with gzip.open(RES / f"{split}_records.jsonl.gz", "rt") as f:
        return [json.loads(x) for x in f]


def scene_score(recs, cfg, fn):
    d = defaultdict(list)
    for r in recs:
        if r["cfg"] == cfg:
            d[r["scene_id"]].append(fn(r))
    return {k: float(np.mean(v)) for k, v in d.items()}


def weights(n):
    rng = np.random.default_rng(BOOT["seed"])
    pick = rng.integers(n, size=(BOOT["n_boot"], n))
    return np.stack([np.bincount(p, minlength=n) for p in pick]).astype(float)


def ci(W, v):
    v = np.asarray(v, float)
    st = W @ v / W.sum(1)
    lo, hi = np.percentile(st, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def ok(B):
    return lambda r: float(bool(r["success"]) and r["total_ms"] <= B)


out, md = {}, ["# P3 test 분석", "", f"주 구성(동결): `{MAIN}`. 장면 점수 = 시드·반복 평균. 대괄호는 장면 단위 bootstrap 95% 구간"
                                     f"({BOOT['n_boot']}회, 모든 비교에 같은 재표집).", ""]
recs = {s: load(s) for s in SPLITS}
cfgs = list(dict.fromkeys(r["cfg"] for r in recs[SPLITS[0]]))

md += ["## 대응 차이(주 구성 − 비교 대상)", "", "| 분할 | 비교 대상 | 예산 | 주 구성 | 비교 대상 | 차이 |", "|---|---|---|---|---|---|"]
out["paired"] = {}
for s in SPLITS:
    ids = sorted({r["scene_id"] for r in recs[s]})
    W = weights(len(ids))
    for other in [c for c in cfgs if c != MAIN]:
        for B in (20.0, 100.0):
            a = scene_score(recs[s], MAIN, ok(B))
            b = scene_score(recs[s], other, ok(B))
            d = ci(W, [a[i] - b[i] for i in ids])
            out["paired"][f"{s}|{other}|{int(B)}"] = dict(main=float(np.mean([a[i] for i in ids])),
                                                         other=float(np.mean([b[i] for i in ids])), diff=d)
            md.append(f"| {s} | {other} | {int(B)} ms | {np.mean([a[i] for i in ids]):.3f} | "
                      f"{np.mean([b[i] for i in ids]):.3f} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] |")
md.append("")

md += ["## ID → OOD 변화(100 ms 성공률)", "", "| 방법 | ID | OOD | 변화 [95%] |", "|---|---|---|---|"]
out["shift"] = {}
if len(SPLITS) == 2:
    for c in cfgs:
        a = scene_score(recs["test"], c, ok(100.0))
        b = scene_score(recs["ood_test"], c, ok(100.0))
        va, vb = np.array(list(a.values())), np.array(list(b.values()))
        rng = np.random.default_rng(BOOT["seed"])
        st = [rng.choice(vb, len(vb)).mean() - rng.choice(va, len(va)).mean() for _ in range(BOOT["n_boot"])]
        lo, hi = np.percentile(st, [2.5, 97.5])
        out["shift"][c] = dict(id=float(va.mean()), ood=float(vb.mean()), diff=[float(vb.mean() - va.mean()), lo, hi])
        md.append(f"| {c} | {va.mean():.3f} | {vb.mean():.3f} | {vb.mean() - va.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    md += ["", "ID와 OOD는 다른 장면이라 독립 bootstrap(분할별 따로 재표집)으로 구간을 냈다.", ""]

md += ["## 장면 유형별 100 ms 성공률", "", "| 분할 | 방법 | both | over_only | near_only |", "|---|---|---|---|---|"]
out["by_kind"] = {}
for s in SPLITS:
    for c in cfgs:
        row = {}
        for k in ("both", "over_only", "near_only"):
            v = [ok(100.0)(r) for r in recs[s] if r["cfg"] == c and r["scene_kind"] == k]
            row[k] = (float(np.mean(v)), len({r["scene_id"] for r in recs[s] if r["scene_kind"] == k}))
        out["by_kind"][f"{s}|{c}"] = row
        md.append(f"| {s} | {c} | " + " | ".join(f"{row[k][0]:.3f} (n={row[k][1]})" for k in row) + " |")
md.append("")

md += ["## 선택 경로 비교(같은 장면, 둘 다 성공한 호출)", "",
       "| 분할 | 방법 | 길이 / RRT 길이 중앙값 | 최소 여유 중앙값(m) | 선택 방식 over 비율 |", "|---|---|---|---|---|"]
out["path"] = {}
for s in SPLITS:
    rrt_len = defaultdict(list)
    for r in recs[s]:
        if r["cfg"] == "rrt" and r["success"] and r["selected_length"]:
            rrt_len[r["scene_id"]].append(r["selected_length"])
    rl = {k: float(np.median(v)) for k, v in rrt_len.items()}
    for c in cfgs:
        rs = [r for r in recs[s] if r["cfg"] == c and r["success"] and r.get("selected_length")]
        ratio = [r["selected_length"] / rl[r["scene_id"]] for r in rs if r["scene_id"] in rl]
        clr = [r["selected_clear"] for r in rs if r.get("selected_clear") is not None]
        over = [r["selected_mode"] == "over" for r in rs if r.get("selected_mode")]
        out["path"][f"{s}|{c}"] = dict(len_ratio_median=float(np.median(ratio)), clear_median=float(np.median(clr)),
                                       over_frac=float(np.mean(over)))
        md.append(f"| {s} | {c} | {np.median(ratio):.3f} | {np.median(clr):.4f} | {np.mean(over):.3f} |")
md.append("")

md += ["## Lula RRT 재시도와 실패", "", "| 분할 | 시도 수 분포 | 경로를 찾았으나 검사 탈락한 이유 | 최종 실패 |", "|---|---|---|---|"]
out["rrt"] = {}
for s in SPLITS:
    rs = [r for r in recs[s] if r["cfg"] == "rrt" and r.get("called")]
    tries = Counter(r["tries"] for r in rs)
    tags = Counter(t for r in rs for t in r["fail_tags"])
    fail = sum(not r["success"] for r in rs)
    out["rrt"][s] = dict(tries=dict(sorted(tries.items())), fail_tags=dict(tags.most_common()), fail=fail, n=len(rs))
    md.append(f"| {s} | {dict(sorted(tries.items()))} | {dict(tags.most_common(4))} | {fail}/{len(rs)} |")
md.append("")

md += ["## 모델 실패(유효 후보 0개) 수", "", "| 분할 | 방법 | 실패 호출 / 전체 | 실패가 난 장면 수 | 장면 유형 |", "|---|---|---|---|---|"]
for s in SPLITS:
    for c in cfgs:
        if c == "rrt":
            continue
        rs = [r for r in recs[s] if r["cfg"] == c and r.get("called")]
        bad = [r for r in rs if not r["success"]]
        md.append(f"| {s} | {c} | {len(bad)}/{len(rs)} | {len({r['scene_id'] for r in bad})} | "
                  f"{dict(Counter(r['scene_kind'] for r in bad))} |")
md.append("")

env = {s: json.loads((RES / f"{s}_env.json").read_text()) for s in SPLITS}
out["env"] = {s: dict(before=e["before"], after=e["after"], seconds=e["seconds"], n_records=e["n_records"])
              for s, e in env.items()}
md += ["## 측정 환경", ""] + [f"- {s}: 기록 {e['n_records']}개, {e['seconds'] / 60:.1f}분, 시작 GPU {e['before']['gpus']}, "
                              f"끝 GPU {e['after']['gpus']}, 시작 loadavg {e['before']['loadavg']}" for s, e in env.items()]
(RES / "p3_analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
(RES / "p3_analysis.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
