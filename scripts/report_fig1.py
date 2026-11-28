"""(이전 보고서용, 그림 한 장 구성) 현재 보고서 그림은 scripts/report_figs.py가 만든다.

보고서 그림 1: (a) 2D 역확산(E4 그림 첫 행), (b)~(d) Isaac Sim OOD 장면에서 세 방법의 손끝 궤적.

입력은 이미 만든 그림과 렌더(results/e4/e4_denoise.png, <P3 결과>/render/*.png)뿐이다. 수치는 fig_candidates.json에서 읽는다.
로봇 팔 장면·대표 구성은 <P3 결과>/fig_scene.json(scripts/p3_pick_fig_scene.py)과 frozen_plan.json에서 읽는다(v1은 고정값).
사용: python scripts/report_fig1.py report/figs/fig1.png [results/p3v2]
"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# 본문과 같은 글꼴(나눔고딕). 보고서 틀의 fonts/에서 읽는다.
KIT = Path(os.environ.get("KMU_KIT", Path.home() / "Developer/kmu-report-template"))
for _f in ("NanumGothic-Regular.ttf", "NanumGothic-Bold.ttf"):
    font_manager.fontManager.addfont(str(KIT / "fonts" / _f))
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "report/figs/fig1_single.png")
P3R = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "results/p3")
if (P3R / "fig_scene.json").exists():
    SCENE = json.loads((P3R / "fig_scene.json").read_text())["scene"]
else:  # v1: 규칙 스크립트 이전에 고른 장면(규칙을 v1 기록에 적용해도 이 장면만 나온다)
    SCENE = "ood_test_00485"
MAIN = json.loads((P3R / "frozen_plan.json").read_text())["budget_mapping"]["100"]["cfg"]
S_MAIN = MAIN.split("ddim")[1].split("-K")[0]
cands = {r["scene_id"]: r for r in json.loads((P3R / "fig_candidates.json").read_text())}[SCENE]


def nvalid(m):
    return sum(cands["methods"][m]["cand_valid"]), len(cands["methods"][m]["cand_valid"])


den = Image.open(ROOT / "results/e4/e4_denoise.png")
# 첫 행(양쪽 장면) 패널 틀: x = 64 + 381.1·i, y = 88~449 (프레임 선 위치를 픽셀로 찾은 값)
PANELS = [(0, "t = 64 (노이즈)"), (2, "t = 33"), (3, "t = 17"), (5, "t = 1"), (6, "최종 후보 K = 4")]
strip = [(den.crop((int(64 + 381.1 * i) - 2, 86, int(64 + 381.1 * i) + 364, 452)), t) for i, t in PANELS]
# render_fig/가 있으면 그 렌더(카메라만 바꾼 것)와 자르기 범위를 쓴다(camera.json).
RD, CROP = P3R / "render", (0, 120, 960, 660)
if (P3R / "render_fig/camera.json").exists():
    RD, CROP = P3R / "render_fig", tuple(json.loads((P3R / "render_fig/camera.json").read_text())["crop"])
renders = [Image.open(RD / f"{SCENE}_{m}.png").crop(CROP) for m in (MAIN, "twohead", "rrt")]
v8, k8 = nvalid(MAIN)
v2, k2 = nvalid("twohead")
titles = [f"(b) Diffusion (DDIM {S_MAIN}단계, K={k8}): 유효 {v8}/{k8}", f"(c) 두 후보 MLP: 유효 {v2}/{k2}",
          "(d) Lula RRT: 선택된 경로"]

W = 170 / 25.4  # 본문 폭 그대로 넣어 글자가 줄지 않게 한다
fig = plt.figure(figsize=(W, W * 0.415), dpi=300)
top = fig.add_gridspec(1, 5, left=0.05, right=0.95, top=0.885, bottom=0.545, wspace=0.10)
bot = fig.add_gridspec(1, 3, left=0.005, right=0.995, top=0.455, bottom=0.085, wspace=0.03)
fig.text(0.01, 0.985, "(a) 2D 점 로봇: DDPM 역확산 중 깨끗한 경로 추정 "
         "(최종 칸에서 실선 = 유효, 점선 = 탈락, 굵은 선 = 선택)", fontsize=7.6, va="top")
for i, (im, t) in enumerate(strip):
    a = fig.add_subplot(top[0, i])
    a.imshow(im)
    a.set_axis_off()
    a.set_title(t, fontsize=7.2, pad=1.5)
for i, (im, t) in enumerate(zip(renders, titles)):
    a = fig.add_subplot(bot[0, i])
    a.imshow(im)
    a.set_axis_off()
    a.set_title(t, fontsize=7.6, loc="left", pad=2)
handles = [Line2D([], [], marker="o", ls="", color=c, ms=3.5, label=lab) for c, lab in
           (("#1a59f2", "벽 위로 넘는 후보"), ("#0da640", "벽 옆으로 도는 후보"), ("#e62626", "검사에서 탈락"),
            ("#8c26bf", "RRT"), ("#222222", "시작"), ("#d9bf1a", "목표"))]
fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, -0.005),
           handletextpad=0.2, columnspacing=1.0)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=300)
print("saved", OUT, "scene", SCENE, (v8, k8), (v2, k2))
