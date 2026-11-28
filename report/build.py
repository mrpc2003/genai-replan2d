"""생성형AI Diffusion 과제 보고서 생성기(표지 없이 본문 최대 3쪽, 본문 11pt, 흑백 디자인).

2026-11-23 공지의 네 항목 순서를 따른다: 1 주제, 2 기존 방법, 3 접근 방식과 AI 활용, 4 실제 결과.
본문 문장은 report/body_ko.json에, 디자인은 report/kr_docx.py(한국형 보고서 틀)에 있다. 표의 수치는 results/에서 읽고,
본문에 적힌 모든 소수·백분율·큰 정수는 결과 파일에서 계산한 값 목록(ALLOWED)에 있어야 빌드된다.
사용(2단계 빌드):
  uv run --with python-docx --with pymupdf --with lxml --with fonttools --with latex2mathml \\
      python ~/Developer/kmu-report-template/build_report.py report/build.py report/out/final.docx --pdf report/out/final.pdf
제출본의 학번은 공개 저장소에 두지 않고 환경변수 REPORT_STUDENT_ID로 넣는다(없으면 표지 줄에서 빠진다).
"""
import ast
import glob
import gzip
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = Path(os.environ.get("KMU_KIT", Path.home() / "Developer/kmu-report-template"))
sys.path[:0] = [str(KIT), str(ROOT / "report")]
from kr_docx import KRReport  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "report/out/report.docx")
REPO = "https://github.com/mrpc2003/genai-replan2d"
R = ROOT / "results"
T = json.loads(Path(os.environ.get("REPORT_BODY", ROOT / "report/body_ko.json")).read_text(encoding="utf-8"))


def J(p):
    return json.loads((R / p).read_text())


def pct(x):
    return f"{x * 100:.1f}"


def pp(x):
    return f"{x * 100:+.1f}"


def ms(x):  # 유효숫자 2~3자리: 1 ms 미만은 소수 둘째 자리
    return f"{x:.2f}" if x < 1 else f"{x:.1f}"


# ================================================================ 결과 파일
e4, e3 = J("e4/test_summary.json"), J("e3/val_summary.json")
e5 = J("e5/e5_summary.json")["summary"]
P3V = "p3v2"  # 로봇 팔 본문·표는 손가락 충돌 구를 넣고 데이터 생성부터 다시 한 결과
p3, pa = J(f"{P3V}/p3_summary.json"), J(f"{P3V}/p3_analysis.json")
plan2, plan3 = J("e3/frozen_plan.json"), J(f"{P3V}/frozen_plan.json")
assert (R / P3V / "frozen_plan.sha256").read_text().split()[0] == hashlib.sha256(
    (R / P3V / "frozen_plan.json").read_bytes()).hexdigest()
rep_t, rep_o = J(f"{P3V}/replay_test.json"), J(f"{P3V}/replay_ood_test.json")
v1_rep = [J(f"p3/replay_{s}.json")["summary"] for s in ("test", "ood_test")]
v1_kin = [J(f"p3/replay_kin_{s}.json")["summary"] for s in ("test", "ood_test")]
v1_rtab = J("p3/replay_tables.json")["splits"]
P3MAIN = plan3["budget_mapping"]["100"]["cfg"]
P3FAST = plan3["budget_mapping"]["10"]["cfg"]
P3MAIN_V1 = J("p3/frozen_plan.json")["budget_mapping"]["100"]["cfg"]
D2MAIN, D2FAST = plan2["budget_mapping"]["100"]["cfg"], plan2["budget_mapping"]["5"]["cfg"]
assert (D2MAIN, D2FAST, P3MAIN, P3FAST) == ("ddpm-ddpm64-K4", "ddpm-ddim16-K4", "ddpm-ddim16-K8", "ddpm-ddim8-K8")
assert plan3["budget_mapping"]["20"]["cfg"] == P3MAIN and plan2["budget_mapping"]["20"]["cfg"] == D2MAIN

# ---------------- 2D
s2 = {sp: e4[sp]["summary"] for sp in ("id_test", "ood_test")}
S2 = lambda sp, c, B=100: s2[sp][c][f"success_{B}"]["mean"]  # noqa: E731
lat2 = {c: s2["id_test"][c]["latency_ms"]["p50"] for c in s2["id_test"]}
pair2 = {sp: e4[sp]["paired"] for sp in s2}
d_tw = {sp: pair2[sp][f"100|{D2MAIN}|twohead"] for sp in s2}
d_pl = {sp: pair2[sp][f"100|{D2MAIN}|planner"] for sp in s2}
assert d_tw["ood_test"][0] > d_tw["id_test"][0] > 0 and d_tw["ood_test"][1] > 0
assert d_pl["id_test"][2] < 0 and d_pl["ood_test"][2] < 0          # 기하 계획기가 2D에서 더 높다(구간 전체 음수)
assert lat2["planner"] < lat2[D2MAIN] / 10                           # 그리고 훨씬 빠르다
single_both2 = s2["id_test"]["single"]["success_100_by_type"]["both"]
tw1, dd1 = s2["ood_test"]["twohead"]["success_100_by_type"], s2["ood_test"][D2MAIN]["success_100_by_type"]
tw_lo, tw_hi = sorted((tw1["up_only"], tw1["down_only"]))
dd_lo, dd_hi = sorted((dd1["up_only"], dd1["down_only"]))
assert single_both2 == 0.0 and tw_hi < 0.6 and dd_lo > 0.9
# 후보 수를 2개로 맞춘 비교와 같은 샘플러 안의 K 효과(test)
k2 = {c: (S2("id_test", c), S2("ood_test", c)) for c in ("ddpm-ddpm64-K2", "ddpm-ddim16-K2", "twohead")}
assert min(k2["ddpm-ddpm64-K2"][1], k2["ddpm-ddim16-K2"][1]) > k2["twohead"][1] + 0.15
assert all(k2[c][0] > k2["twohead"][0] for c in ("ddpm-ddpm64-K2", "ddpm-ddim16-K2"))
kk = {c: (S2("id_test", c), S2("ood_test", c), lat2[c]) for c in ("ddpm-ddim16-K2", D2FAST, "ddpm-ddpm64-K2", D2MAIN)}
# val 격자(지연 중앙값 대 성공률)
g = {k: (v["success_100"]["mean"], v["latency_ms"]["p50"]) for k, v in e3.items()}
assert {int(k.split("ddim")[1].split("-")[0]) for k in e3 if "ddim" in k} == {8, 16, 32}
assert g["ddpm-ddim16-K4"][0] - g["ddpm-ddim16-K1"][0] > 0.1 > g["ddpm-ddim32-K4"][0] - g["ddpm-ddim8-K4"][0]
assert g["ddpm-ddim16-K4"][1] - g["ddpm-ddim16-K1"][1] < 1 < g["ddpm-ddim32-K4"][1] - g["ddpm-ddim8-K4"][1]
# 역확산 추적(E5)과 얕은 위반
dir_id, dir_ood = e5["id_test"]["dir_stable"][0], e5["ood_test"]["dir_stable"][0]
val_id, val_ood = e5["id_test"]["valid_stable"][0], e5["ood_test"]["valid_stable"][0]
with gzip.open(R / "e5/e5_records.jsonl.gz", "rt") as f:
    e5r = [json.loads(x) for x in f]
shallow = {}
for sp in ("id_test", "ood_test"):
    fin = [r["margin_tail"][-1] for r in e5r if r["split"] == sp and not r["final_valid"] and "obstacle" in r["final_tags"]]
    shallow[sp] = sum(m >= -0.005 for m in fin) / len(fin)
assert round(dir_ood) <= round(dir_id) < 16 and 32 < round(val_id) <= round(val_ood)

# ---------------- 로봇 팔
P = lambda sp, c, B="100.0": p3[sp][c][B]["point"]  # noqa: E731
lat3 = {c: p3["test"][c]["lat_median"] for c in p3["test"]}
pp3 = pa["paired"]
d3_tw = {sp: pp3[f"{sp}|twohead|100"]["diff"] for sp in ("test", "ood_test")}
assert d3_tw["ood_test"][0] > d3_tw["test"][0] > 0 and d3_tw["ood_test"][1] > 0 and d3_tw["ood_test"][0] < 0.05
assert P("test", "rrt", "20.0") < 0.3 < 0.99 < P("test", "rrt") and P("test", P3MAIN, "20.0") > 0.99
assert P("test", "twohead", "20.0") > 0.98 and lat3["twohead"] < lat3[P3MAIN] / 1.5   # 두 후보 MLP도 짧은 예산에서 높고 빠르다
single3_both = pa["by_kind"]["test|single"]["both"][0]
assert single3_both < 0.05
path_main, path_rrt = pa["path"][f"test|{P3MAIN}"], pa["path"]["test|rrt"]
assert path_main["len_ratio_median"] < 1 and path_main["clear_median"] > 1.5 * path_rrt["clear_median"]
# 재생: 선택 경로 하나씩(시드 11, 반복 0). 분모 = 재생한 경로 수
recs = rep_t["records"] + rep_o["records"]
assert {(r["seed"]) for r in recs if r["cfg"] != "rrt"} == {11} and rep_t["mode"] == "physics" and rep_t["margin"] == 0.01


def replay(c):
    xs = [r for r in recs if r["cfg"] == c]
    n = len(xs)
    reach = sum(r["final_ee_err_m"] < 0.02 for r in xs) / n
    free = sum(r["hit_steps"] == 0 for r in xs) / n
    both = sum(r["hit_steps"] == 0 and r["final_ee_err_m"] < 0.02 for r in xs) / n
    marg = sum(r["hit_steps_margin"] == 0 for r in xs) / n
    by = [sum(r["cfg"] == c for r in d["records"]) for d in (rep_t, rep_o)]
    return dict(n=n, by=by, reach=reach, free=free, both=both, marg=marg)


RPm, RPr = replay(P3MAIN), replay("rrt")
for k in ("free", "reach", "marg"):  # 요약 파일 값과 같은지
    key = {"free": "contact_free", "reach": "reached_2cm", "marg": "margin_free"}[k]
    w = (rep_t["summary"][P3MAIN][key] * rep_t["summary"][P3MAIN]["n"]
         + rep_o["summary"][P3MAIN][key] * rep_o["summary"][P3MAIN]["n"]) / RPm["n"]
    assert abs(w - RPm[k]) < 1e-9, k
assert RPm["free"] > 0.99 and RPr["free"] > 0.98 and abs(RPm["free"] - RPr["free"]) < 0.02 and RPm["marg"] > RPr["marg"] + 0.15
assert max(rep_t["finger_start"]) < 1e-3


def wavg(xs, key):
    return sum(x[key] * x["n"] for x in xs) / sum(x["n"] for x in xs)


v1_free = wavg([x[P3MAIN_V1] for x in v1_rep], "contact_free")
v1_kfree = wavg([x[P3MAIN_V1] for x in v1_kin], "contact_free")
v1_rr_free = wavg([x["rrt"] for x in v1_rep], "contact_free")
fg = [v1_rtab[s]["finger"][f"{m}|{c}"] for s in ("test", "ood_test") for m in ("물리", "기구학") for c in (P3MAIN_V1, "rrt")]
fg_frac = sum(x["any_finger"] for x in fg) / sum(x["hits"] for x in fg)
assert abs(v1_kfree - v1_free) < 0.01 and fg_frac > 0.95 and RPm["free"] > v1_free + 0.02
_cf = J(f"{P3V}/check_fingers_v1.json")
assert J(f"{P3V}/check_env.json")["lula_collision_agree"] == 1.0 and _cf["n_spheres"] == 63
N_FSPH = len(J(f"{P3V}/finger_descriptor.json")["centers"])
_fyaml = (ROOT / "sim/p3/franka_descriptor_fingers.yaml").read_text()
assert N_FSPH == 4 and "panda_leftfinger" in _fyaml and "panda_rightfinger" in _fyaml
ov = J(f"{P3V}/scene_overlap.json")  # scripts/p3_scene_overlap.py (첫 실행·수정 후 데이터 SHA-256 대조 후 계산)
assert ov["test"]["sha_new"] == plan3["data_sha256"]["test"] and ov["ood_test"]["sha_new"] == plan3["data_sha256"]["ood_test"]

# ---------------- 진행 과정(표 2)
pil = J("e1/pilot.json")["models"]["ddpm"]
pil_cur = {c["update"]: c["val"]["success_rate"] for c in pil["curve"]}
p5k, p20k = pil_cur[5000], pil_cur[20000]
ext_c, ext_cos = J("e1/extend_constant.json")["pilot"]["ddpm"], J("e1/extend_cosine.json")["pilot"]["ddpm"]
ema200, cos200 = ext_c[-1]["ema"]["val_K2"]["success_rate"], ext_cos[-1]["ema"]["val_K2"]["success_rate"]
lt1_a, lt1_b = ext_c[0]["ema"]["loss_t"]["1"], ext_c[-1]["ema"]["loss_t"]["1"]
pierce20_ema = ext_c[0]["ema"]["val_K2"]["margin"]["inside_obstacle"]
pierce20, pierce200 = (ext_c[0]["raw"]["val_K2"]["margin"]["inside_obstacle"],
                       ext_c[-1]["ema"]["val_K2"]["margin"]["inside_obstacle"])
assert round(pierce20_ema * 100) == 40
assert max(p5k, p20k) < 0.5 < ema200 and cos200 < ema200 - 0.1 and lt1_b < lt1_a / 2 and pierce20 > 0.4 > 0.02 > pierce200


def curve(kind):
    cur = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(R / f"e2/val_curve_{kind}_s*.json")))]
    ups = [x["update"] for x in cur[0]["rows"]]
    return {u: sum([x for x in c["rows"] if x["update"] == u][0]["success_rate"] for c in cur) / len(cur) for u in ups}


cur_tw = curve("twohead")
assert max(cur_tw, key=cur_tw.get) == 40000 and cur_tw[400000] < cur_tw[40000] - 0.1
v3 = J("p3/p3_summary.json")["val"]  # 표 2 넷째 줄은 첫 실행 때의 결정
v3top = min(v3[c]["100.0"]["point"] for c in (P3MAIN_V1, "twohead", "rrt"))
assert v3top > 0.99
ovr = J("e1/overfit.json")["models"]
ov_n = ovr["single"]["curve"][-1]["pure"]["n_scenes"]
ov_single = max(c["pure"]["success_rate"] for c in ovr["single"]["curve"])
assert ov_single <= 0.5 and ovr["twohead"]["curve"][-1]["pure"]["success_rate"] == 1.0 and ov_n == 8
assert sorted(J("e1/overfit.json")["scene_types"]) == ["both"] * 4 + ["down_only"] * 2 + ["up_only"] * 2


# ---------------- 본문 설정값과 코드·동결 계획·기록의 대조
def consts(path):
    out = {}
    for node in ast.parse((ROOT / path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def src(path):
    return (ROOT / path).read_text(encoding="utf-8")


c2, c3 = consts("replan2d/config.py"), consts("sim/p3/env.py")
e0 = J("e0/e0_report.json")["summary"]
assert e0["handmade_pass"] == e0["handmade_total"] == 12 and e0["boundary_pass"] == e0["boundary_total"] == 16
assert c2["H"] == 16 and (c2["H"] - 2) * 2 == 28 and c2["R"] == 0.02
assert c3["H"] == 16 and c3["DOF"] == 7 and (c3["H"] - 2) * c3["DOF"] == 98 and c3["MARGIN"] == 0.01
assert "COND_DIM = 2 * DOF + 5" in src("sim/p3/env.py") and 2 * c3["DOF"] + 5 == 19
assert c2["OBS_W_ID"] == (0.12, 0.22) and c2["OBS_W_OOD"] == (0.26, 0.34)
assert "thick=(0.04, 0.14)" in src("sim/p3/scenes.py") and "dict(RANGES, thick=(0.14, 0.22))" in src("sim/p3/scenes.py")
assert src("replan2d/models.py").split("def _body")[1].split("\n\n")[0].count("nn.SiLU()") == 3
assert "time_dim=32" in src("replan2d/models.py") and "sinusoidal_embedding" in src("replan2d/models.py")
assert "hidden=256" in src("replan2d/models.py") and "from replan2d.models import" in src("sim/p3/train_p3.py")
_tr, _l2, _l3 = src("replan2d/train.py"), src("scripts/e2_launch.sh"), src("scripts/p3_train_all.sh")
assert "lr: float = 3e-4" in _tr and "T: int = 64" in _tr and "torch.optim.AdamW" in _tr and "weight_decay: float = 1e-4" in _tr
assert "batch_size: int = 256" in _tr and "--updates 400000" in _l2 and "--ema-decay 0.999" in _l2 and "for s in 11 29 47" in _l2
assert "--updates 400000" in _l3 and "default=3e-4" in src("sim/p3/train_p3.py")
assert "def cosine_schedule(T=64" in src("replan2d/diffusion.py") and "결정적 DDIM" in src("replan2d/diffusion.py")
assert plan2["budgets_ms"] == [5.0, 20.0, 100.0] and plan3["budgets_ms"] == [10.0, 20.0, 100.0]
assert plan3["seeds"] == [11, 29, 47] and plan3["test_repeats"] == plan2["test_repeats"] == 5
assert plan3["bootstrap"]["n_boot"] == plan2["bootstrap"]["n_boot"] == 2000
assert plan3["rrt"]["max_ms"] == 1000.0 and plan3["rrt"]["max_tries"] == 8
assert "WARMUP = 5" in src("scripts/timed_eval.py") and "WARMUP = 5" in src("sim/p3/p3_exp.py")
assert "torch.cuda.synchronize()" in src("sim/p3/p3eval.py") and "torch.cuda.synchronize()" in src("scripts/timed_eval.py")
assert "return bool(r[\"success\"]) and r[\"total_ms\"] <= B" in src("sim/p3/p3_exp.py")
assert {k: v["n"] for k, v in J(f"{P3V}/data_manifest.json")["splits"].items()} == {
    "train": 40000, "val": 500, "test": 500, "ood_test": 500}
_log = src("notes/experiment_log.md")
assert "| train | 1000 / 500 / 500 |" in _log and "| id_test | 150 / 75 / 75 |" in _log and "| ood_test | 150 / 75 / 75 |" in _log
assert J("e4/test_env.json")["env"]["gpu_name"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
assert "RTX PRO 6000 Blackwell" in (R / P3V / "host_info.txt").read_text()
assert rep_t["isaac_sim"].startswith("5.1.0") and abs(rep_t["physics_dt"] - 1 / 120) < 1e-12

# ================================================================ 본문 수치 대조
# 본문·캡션·표 2에 적힌 소수·백분율·네 자리 이상 정수는 아래 목록(결과 파일에서 계산)에 있어야 한다.
v = []
for sp in ("id_test", "ood_test"):
    v += [pct(S2(sp, c)) for c in (D2MAIN, "twohead", "single", "planner", "ddpm-ddpm64-K2", "ddpm-ddim16-K2", D2FAST)]
    v += [pct(x) for x in d_tw[sp] + d_pl[sp]]
v += [pct(S2("id_test", D2FAST, 5)), pct(single_both2), pct(tw_lo), pct(tw_hi), pct(dd_lo), pct(dd_hi)]
v += [ms(lat2[c]) for c in lat2] + [f"{lat2[c]:.1f}" for c in lat2]
for k_, (sv, lv) in g.items():
    v += [pct(sv), f"{lv:.1f}"]
v += [f"{g['ddpm-ddpm64-K4'][1] - g['ddpm-ddpm64-K1'][1]:.1f}", f"{g['ddpm-ddim32-K4'][1] - g['ddpm-ddim8-K4'][1]:.1f}",
      f"{g['ddpm-ddim16-K4'][1] - g['ddpm-ddim16-K1'][1]:.1f}"]
v += [f"{dir_id:.0f}", f"{dir_ood:.0f}", f"{val_id:.0f}", f"{val_ood:.0f}", f"{min(shallow.values()) * 100:.0f}",
      f"{max(shallow.values()) * 100:.0f}", "0.005"]
for sp in ("test", "ood_test"):
    for c in (P3MAIN, "twohead", "single", "rrt"):
        v += [pct(P(sp, c)), pct(P(sp, c, "20.0"))]
    v += [pct(x) for x in d3_tw[sp]]
v += [pct(P("test", P3FAST, "10.0")), pct(P("ood_test", P3FAST, "10.0")), ms(lat3[P3FAST])]
v += [ms(lat3[c]) for c in lat3] + [pct(single3_both), f"{path_main['len_ratio_median']:.2f}",
                                     f"{path_main['clear_median'] * 100:.1f}", f"{path_rrt['clear_median'] * 100:.1f}"]
for X in (RPm, RPr):
    v += [f"{X['n']:,}", str(X["n"]), *map(str, X["by"]), pct(X["reach"]), pct(X["free"]), pct(X["both"]), pct(X["marg"])]
v += [f"{(1 - RPr['marg']) * 100:.0f}", pct(v1_free), pct(1 - v1_free), pct(v1_rr_free), f"{fg_frac * 100:.0f}"]
v += [str(ov[s]["shared"]) for s in ("test", "ood_test")]
v += [pct(p5k), pct(p20k), f"{pierce20 * 100:.0f}", f"{pierce20_ema * 100:.0f}", f"{lt1_a:.3f}", f"{lt1_b:.3f}", pct(pierce200), pct(ema200),
      pct(cos200), pct(cur_tw[40000]), pct(cur_tw[400000]), pct(v3top), pct(ov_single), "100.0"]
# 설정값(위 consts·src 대조를 통과한 것)
v += ["0.02", "0.12", "0.22", "0.26", "0.34", "0.04", "0.14", "0.999", "2,000", "40,000", "1,000", "5.1.0", "6000"]
ALLOWED = {x.lstrip("+-") for x in v}
SMALL_OK = {str(i) for i in range(0, 101)} | {"120", "256", "512", "300", "500", "1000", "4.1", "4.2"}  # 4.1·4.2 = 절 번호
NUM = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)*(?:e-?\d+)?")


def check_numbers(text, where):
    bad = []
    for m in NUM.finditer(text.replace("−", "-")):
        tok = m.group(0)
        if re.fullmatch(r"\d+e-?\d+", tok):
            continue                           # 3e-4, 1e-4(학습 설정, 위에서 코드와 대조)
        if tok in SMALL_OK or tok in ALLOWED:
            continue
        if "." in tok or "," in tok or len(tok) >= 4:
            bad.append(tok)
        else:
            bad.append(tok)
    assert not bad, (where, bad)


BODY_KEYS = [k for k in T if isinstance(T[k], str)]
for k in BODY_KEYS:
    check_numbers(T[k], k)
for i, row in enumerate(T["tab3_rows"]):
    for cell in row:
        check_numbers(cell, f"tab3_rows[{i}]")
FORBID = ["Hermes", "Codex", "Gemini", "GPT", "Claude", "레이블", "습니다", "합니다", "v1", "v2", "p3v2", "E5", "R1"]
_all = " ".join(T[k] for k in BODY_KEYS) + " ".join(c for r in T["tab3_rows"] for c in r)
assert not [w for w in FORBID if w in _all], [w for w in FORBID if w in _all]

# ================================================================ 문서
# 조판 치수(한국형 보고서): 본문 명조 10 pt·줄 간격 160%·자간 -2%, 문단 뒤 5 pt, 장 제목 앞 16 pt.
# 줄 간격은 1.5배 밑으로 줄이지 않는다. REPORT_LAYOUT·REPORT_KR(JSON)으로 덮어써 탐색할 수 있다.
LAYOUT = dict(body_pt=10.0, line=1.6, letter=-0.02, para_after=5.0, cell_pad=1.0, table_line=1.4,
              block_before=6, block_after=7, fig_w=155)
KR = json.loads(os.environ.get("REPORT_KR", "{}"))   # kr_docx 세부 치수(제목·캡션·표·참고문헌 크기) 탐색용
LAYOUT.update(json.loads(os.environ.get("REPORT_LAYOUT", "{}")))
assert LAYOUT["line"] >= 1.5
rep = KRReport(
    cover=dict(kicker="", title="장애물 변화 후 경로 재계획",
               subtitle="Conditional Diffusion의 다중 후보 생성과 계산 비용 분석",
               과목명="생성형AI", 담당교수="이현기 교수님", 학과="인공지능학부", 학번=os.environ.get("REPORT_STUDENT_ID", ""), 이름="김우현"),
    header="생성형AI  ·  장애물 변화 후 경로 재계획", link=REPO, toc=False, cover_page=False,
    body_pt=LAYOUT["body_pt"], line_ratio=LAYOUT["line"], letter_em=LAYOUT["letter"], cell_pad=LAYOUT["cell_pad"],
    table_line=LAYOUT["table_line"], margins=(20, 20, 17, 20), header_mm=10, footer_mm=8,
    para_after=LAYOUT["para_after"], layout=KR)

rep.h1("1. 주제와 풀고자 한 문제")
rep.para(T["s1_p1"])
rep.para(T["s1_p2"])

rep.h1("2. 기존 방법")
rep.para(T["s2_p1"])
rep.para(T["s2_p2"])

rep.h1("3. 접근 방식과 AI 활용")
rep.para(T["s3_p1"], keep_next=True)
rep.equation(r"\mathcal{L}(\theta)=\mathrm{E}_{t,z_0,c,\varepsilon}\left\|{\varepsilon-\varepsilon_\theta\left(\sqrt{\bar{\alpha}_t}\,"
             r"z_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon,\;t,\;c\right)}\right\|^2", before=4, after=4)
rep.para(T["s3_p2"])
rep.para(T["s3_p3"])
rep.para(T["s3_ai"])

rep.h1("4. 실제 결과")
HEAD = ["방법", "ID", "OOD", "ID 5 ms", "Latency", "ID", "OOD", "ID 20 ms", "Latency"]
METH = [("Diffusion", D2MAIN, D2FAST, P3MAIN), ("Two-head MLP", "twohead", "twohead", "twohead"),
        ("Single MLP", "single", "single", "single"), ("Geometric / Lula RRT", "planner", "planner", "rrt")]
vals = [[S2("id_test", c2), S2("ood_test", c2), S2("id_test", cf, 5), lat2[c2],
         P("test", c3), P("ood_test", c3), P("test", c3, "20.0"), lat3[c3]] for _, c2, cf, c3 in METH]
fmtv = [[pct(x) if j % 4 != 3 else ms(x) for j, x in enumerate(r)] for r in vals]
bold = set()
for j in range(8):                           # 열마다 최선값(성공률 최대, 지연 최소; 표시값 기준)을 굵게
    col = [float(r[j]) for r in fmtv]
    best = min(col) if j % 4 == 3 else max(col)
    bold |= {(i, j + 1) for i, x in enumerate(col) if x == best}
rep.table(HEAD, [[lab] + fmtv[i] for i, (lab, *_r) in enumerate(METH)], (T["tab1_title"], T["tab1_desc"]),
          widths_mm=[37.6] + [16.6] * 8, bold_cells=bold, unit="성공률 %, Latency ms", vsep=(1, 5),
          before=LAYOUT["block_before"], after=LAYOUT["block_after"], data_sans=True,
          groups=[("", 1), ("2D Point Robot (test 각 300장면)", 4), ("로봇 팔 (test 각 500장면)", 4)])
rep.para(T["s4_multi"])
rep.figure(str(ROOT / "report/figs/fig1.png"), LAYOUT["fig_w"], (T["fig1_title"], T["fig1_desc"]),
           before=LAYOUT["block_before"], after=LAYOUT["block_after"])
rep.para(T["s4_sk"])
rep.para(T["s4_robot"])
rep.figure(str(ROOT / "report/figs/fig2.png"), LAYOUT["fig_w"], (T["fig2_title"], T["fig2_desc"]),
           before=LAYOUT["block_before"], after=LAYOUT["block_after"])

rep.h2("4.1 실험 과정의 시행착오와 개선")
rep.para(T["s41_lead"], keep_next=True)
rep.table(["관찰된 문제 및 중간 결과", "개선 및 적용 내용"], T["tab3_rows"], T["tab2_title"], widths_mm=[86, 84],
          align=["L", "L"], before=LAYOUT["block_before"], after=LAYOUT["block_after"])

rep.h2("4.2 배운 것과 한계")
rep.para(T["s42_theory"])
rep.para(T["s42_limits"])
rep.para(T["s42_conclusion"])
rep.references("참고문헌", [
    "J. Ho, A. Jain, P. Abbeel. Denoising Diffusion Probabilistic Models. *NeurIPS*, 2020.",
    "J. Song, C. Meng, S. Ermon. Denoising Diffusion Implicit Models. *ICLR*, 2021.",
    "A. Q. Nichol, P. Dhariwal. Improved Denoising Diffusion Probabilistic Models. *ICML*, 2021.",
    "M. Janner, Y. Du, J. B. Tenenbaum, S. Levine. Planning with Diffusion for Flexible Behavior Synthesis. *ICML*, 2022.",
    "C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, S. Song. Diffusion Policy: Visuomotor Policy Learning "
    "via Action Diffusion. *RSS*, 2023.",
    "J. Carvalho, A. T. Le, M. Baierl, D. Koert, J. Peters. Motion Planning Diffusion: Learning and Planning of Robot "
    "Motions with Diffusion Models. *IROS*, 2023.",
])
rep.save(OUT)
print("saved", OUT)
