"""P3 Isaac Sim 재생 결과를 표로 정리한다.

입력: results/p3/replay_{test,ood_test}.json(물리 모드), 있으면 replay_kin_{test,ood_test}.json(기구학 모드),
      results/p3/{test,ood_test}_records.jsonl.gz(선택 경로의 공통 검사기 여유 selected_clear).
출력: results/p3/replay_tables.md, results/p3/replay_tables.json

물리 모드는 관절 PD 위치 제어로 경로를 따라가므로 추종 오차가 섞인다. 기구학 모드는 관절을 명령 자세에 바로
놓으므로 경로 자체의 겹침만 남는다. 1 cm 여유 겹침은 상자를 1 cm 키워 질의하므로 모서리 근처에서 보수적이다.
"""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/p3")  # v2: results/p3v2
SPLITS = ("test", "ood_test")
ORDER = ("ddpm-ddim8-K8", "ddpm-ddim16-K4", "ddpm-ddpm64-K4", "twohead", "single", "rrt")
FINGERS = {"panda_leftfinger", "panda_rightfinger"}
FINGER = FINGERS | {"panda_hand"}
BINS = ((0.0, 0.02, "<2 cm"), (0.02, 0.03, "2~3 cm"), (0.03, 0.05, "3~5 cm"), (0.05, 9.0, ">=5 cm"))


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def clear_map(split):
    out = {}
    with gzip.open(R / f"{split}_records.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("success"):
                out[(r["cfg"], r["seed"], r["repeat"], r["scene_id"])] = r["selected_clear"]
    return out


def ordered_cfgs(keys):
    ks = list(keys)
    extra = [c for c in sorted(ks) if c not in ORDER]
    out = []
    for c in ORDER:
        if c == "twohead":
            out.extend(extra)
        if c in ks:
            out.append(c)
    return out


def main():
    res = {"splits": {}}
    md = ["# P3 Isaac Sim 재생", "",
          "test에서 반환된 선택 경로를 장면마다 하나씩(시드·반복은 경로 파일 기준) Isaac Sim 5.1.0에서 실행했다.",
          "접촉 = Franka 충돌체와 벽 상자의 PhysX 겹침이 한 단계라도 있음. 1 cm·0.5 cm 여유 = 상자를 그만큼 키워 같은 질의.",
          "물리 = 관절 PD 위치 제어(0.005 rad 간격 명령, 120 Hz). 기구학 = 관절을 명령 자세에 바로 놓기(추종 오차 없음).", ""]
    for sp in SPLITS:
        phy, kin = load(f"replay_{sp}.json"), load(f"replay_kin_{sp}.json")
        if phy is None:
            raise SystemExit(f"replay_{sp}.json 없음")
        cm = clear_map(sp)
        cfgs = ordered_cfgs(phy["summary"].keys())
        rows = []
        md += [f"## {sp}", "",
               "| 방법 | 경로 수 | 물리 접촉 없음 | 물리 1 cm 여유 | 물리 2 cm 도달 | 손끝 오차 중앙값(mm) | 추종 오차 최대 중앙값(rad) "
               "| 기구학 접촉 없음 | 기구학 1 cm 여유 | 기구학 0.5 cm 여유 |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for c in cfgs:
            if c not in phy["summary"]:
                continue
            s = phy["summary"][c]
            k = (kin or {}).get("summary", {}).get(c)
            row = dict(cfg=c, n=s["n"], phys=s, kin=k)
            rows.append(row)
            kcol = (f"{k['contact_free']:.3f} | {k['margin_free']:.3f} | {k['half_margin_free']:.3f}" if k else "- | - | -")
            md.append(f"| {c} | {s['n']} | {s['contact_free']:.3f} | {s['margin_free']:.3f} | {s['reached_2cm']:.3f} | "
                      f"{s['final_ee_err_mm_median']:.2f} | {s['track_err_rad_median']:.3f} | {kcol} |")
        md.append("")
        # 선택 경로 여유 구간별 접촉률
        md += ["선택 경로의 공통 검사기 최소 여유(구간)별 접촉률. 괄호는 경로 수.", "",
               "| 방법 | 모드 | " + " | ".join(b[2] for b in BINS) + " |", "|---|---|" + "---|" * len(BINS)]
        bins_out = {}
        for mode, rep in (("물리", phy), ("기구학", kin)):
            if rep is None:
                continue
            for c in cfgs:
                recs = [x for x in rep["records"] if x["cfg"] == c]
                if not recs:
                    continue
                cells, cb = [], []
                for lo, hi, lab in BINS:
                    hits = [x["hit_steps"] > 0 for x in recs
                            if (cl := cm.get((x["cfg"], x["seed"], 0, x["scene_id"]))) is not None and lo <= cl < hi]
                    cb.append(dict(bin=lab, n=len(hits), contact_rate=(sum(hits) / len(hits)) if hits else None))
                    cells.append(f"{sum(hits) / len(hits):.2f} ({len(hits)})" if hits else "- (0)")
                bins_out[f"{mode}|{c}"] = cb
                md.append(f"| {c} | {mode} | " + " | ".join(cells) + " |")
        md.append("")
        # 접촉 링크: 손가락·손만 닿은 경로 비율. 공통 검사기(Lula rmpflow 충돌 구)는 panda_hand 구가 손 프레임 z 7.4 cm까지만
        # 덮고 손가락 링크에는 구가 없다(손끝 기준점 right_gripper는 z 10 cm).
        md += ["접촉 경로 중 손가락 링크가 닿은 경로와 손가락·손 링크만 닿은 경로.", "",
               "| 방법 | 모드 | 접촉 경로 | 손가락 포함 | 손가락·손만 |", "|---|---|---|---|---|"]
        fing = {}
        for mode, rep in (("물리", phy), ("기구학", kin)):
            if rep is None:
                continue
            for c in cfgs:
                hit = [x for x in rep["records"] if x["cfg"] == c and x["hit_steps"] > 0]
                if not [x for x in rep["records"] if x["cfg"] == c]:
                    continue
                fo = sum(bool(s := {h.split("/")[3] for h in (x["hit_colliders"] or [])}) and s <= FINGER for x in hit)
                af = sum(bool({h.split("/")[3] for h in (x["hit_colliders"] or [])} & FINGERS) for x in hit)
                fing[f"{mode}|{c}"] = dict(hits=len(hit), any_finger=af, finger_only=fo)
                md.append(f"| {c} | {mode} | {len(hit)} | {af} | {fo} |")
        md.append("")
        res["splits"][sp] = dict(rows=rows, by_clear=bins_out, finger=fing,
                                 meta={m: {k: v for k, v in r.items() if k not in ("summary", "records")}
                                       for m, r in (("physics", phy), ("kinematic", kin)) if r})
    (R / "replay_tables.md").write_text("\n".join(md) + "\n")
    (R / "replay_tables.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
