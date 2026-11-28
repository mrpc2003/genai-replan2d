English | [한국어](README.ko.md)

<div align="center">

# 🤖 Path Replanning After Obstacle Changes

### Multi-candidate generation with Conditional Diffusion and its compute cost

*An individual assignment (free Diffusion topic) for 생성형AI (Generative AI) at 국민대학교 (Kookmin University), 2026-11. A conditional DDPM trained from scratch generates K candidate paths, and a common checker returns the shortest valid one. It is tested on a 2D point robot and, in place of a real robot, on a 7-joint Franka arm in Isaac Sim 5.1.0. The experiments and the 3-page report are complete; the work was done in a private repository from 2026-11-21, which has been public since 2026-11-28.*

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Isaac_Sim-5.1.0-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="Isaac Sim 5.1.0" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest" />
</p>

<p>
  <img src="https://img.shields.io/badge/Tests-85_passed-2E7D32?style=flat-square" alt="85 tests passed" />
  <img src="https://img.shields.io/badge/Test_Split-Run_Once-1F4E79?style=flat-square" alt="Test split run once" />
  <img src="https://img.shields.io/badge/Coursework-Generative_AI-555555?style=flat-square" alt="Coursework: Generative AI" />
  <img src="https://img.shields.io/badge/License-Not_specified-lightgrey?style=flat-square" alt="License not specified" />
</p>

</div>

---

## 📑 Table of Contents

- [About](#-about)
- [Results](#-results)
- [What Was Verified](#-what-was-verified)
- [Scope](#-scope)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Reproducing](#-reproducing)
- [What Is (Not) in Git](#-what-is-not-in-git)
- [Author](#-author)

## 🧭 About

When a new obstacle blocks the path a robot is following, the robot has to plan again from its current state to the goal. With the start, the goal and the obstacle as the condition, a conditional DDPM generates K path candidates, and the planner returns the shortest candidate that passes a common checker. Inside the same planning function it is compared with a single MLP, a two-candidate (Two-head) MLP and an existing planner. The idea was checked first on a 2D point robot, then again on a 7-joint Franka arm (P3) in Isaac Sim 5.1.0 instead of a real robot.

The generated objects are path coordinates (2D waypoints and joint-space paths), not images. No public pretrained model is used.

## 🎯 Results

Test success rates (%) under a 100 ms budget and one shorter budget per setting, with median latency (ms). Diffusion is DDPM 64 steps with K=4 in 2D (the 5 ms column uses DDIM 16 steps) and DDIM 16 steps with K=8 on the robot arm. This is Table 1 of the report, which `report/build.py` reads from `results/`.

| Method | 2D ID | 2D OOD | 2D ID 5 ms | 2D latency | Arm ID | Arm OOD | Arm ID 20 ms | Arm latency |
|---|---|---|---|---|---|---|---|---|
| Diffusion | 98.6 | 93.6 | 97.9 | 12.8 | 100.0 | 99.8 | 100.0 | 7.6 |
| Two-head MLP | 91.6 | 66.3 | 91.6 | 0.56 | 98.8 | 95.5 | 98.8 | 3.9 |
| Single MLP | 39.6 | 28.7 | 39.6 | 0.34 | 17.3 | 21.3 | 17.3 | 3.9 |
| Geometric planner / Lula RRT | 100.0 | 100.0 | 100.0 | 0.67 | 99.2 | 98.8 | 26.4 | 22.0 |

The 2D test sets have 300 scenes each and the robot-arm test sets 500 scenes each.

Isaac Sim physics replay of the selected robot-arm paths covered 998 Diffusion paths (ID 500, OOD 498) and 990 RRT paths (ID 496, OOD 494). Both reach the goal within 2 cm in 99.2% of cases. Contact-free: 99.8% vs 99.1%. Both conditions together: 99.0% vs 98.3%. Contact-free against walls enlarged by 1 cm on each face: 97.6% vs 78.6%.

## 🧪 What Was Verified

- Checkpoints and inference settings were chosen and frozen on val only, and test was run once. For 2D and P3 v1 the frozen plan was committed first; for P3 v2 (Colab) its sha256 was written to a file and the test stage checked that value before opening test.
- Numbers are means over 3 training seeds × repeats; intervals are scene-level bootstrap 95%.
- Latency is the wall-clock time of one call of the planning function (check the existing path → generate candidates → check all → return the shortest valid candidate). The GPU is synchronized before the start and after selection, and 5 warm-up calls per configuration are discarded. Learned models run on one GPU; Lula RRT runs single-threaded on the CPU of the same machine.
- Success under a time budget is classified afterwards as "returned a valid path and that call's latency was within the budget" (only RRT retries, up to 8 times and 1000 ms).
- P3 v2 test scenes were regenerated with the same rule and seed as v1. Because the collision model changed, 428 of 500 test scenes and 484 of 500 OOD test scenes are identical to v1 (`scripts/p3_scene_overlap.py` → `results/p3v2/scene_overlap.json`).
- Frozen-plan sha256 values (checked with `--plan-sha` when test is run):
  - 2D: `9302af4717415b7f44a2190373bd3f3681acb72f708d5b0736d9079f90dd7e84`
  - P3 v1: `5c66d685700f2946f77761911bffc18b715d17f24984846bdb9497961086d65d`
  - P3 v2: `37ffab64bdaec171a5215bbeba0e260e610deea9255f59e5b3fd7e35cfb755cf`
- `tests/` holds verification code written separately from the implementation (an exact rational-arithmetic reference checker and hand-computed scenes); `python -m pytest -q tests` passed 85 tests on 2026-11-28.
- `report/build.py` compares every decimal, percentage and large integer in the report text, captions and tables with values computed from `results/` and with code constants, and stops on any mismatch.

## ✨ Scope

| Stage | Content | Run | Results |
|---|---|---|---|
| E0 | Common checker, scene and demonstration validation | `scripts/e0_check.py` | `results/e0/` |
| E1 | Training checks (overfitting, pilot, schedule) | `scripts/e1_run.py`, `e1_extend.py` | `results/e1/` |
| E2 | Main training for 400,000 updates (seeds 11·29·47, EMA 0.999), checkpoint chosen on val | `scripts/e2_launch.sh` | `results/e2/` |
| E3 | Freeze the inference setting (S, K) per budget on val | `scripts/e3_launch.sh` | `results/e3/frozen_plan.json` |
| E4 | One run on ID and OOD test | `scripts/e4_launch.sh <sha256>` | `results/e4/` |
| E5 | The denoising step at which direction and validity are decided | `scripts/e5_denoise.py` | `results/e5/` |
| P3 | Franka joint-space replanning, Lula RRT comparison, Isaac Sim physics replay (first run, v1) | `scripts/p3_train_all.sh`, `sim/p3/p3_exp.py`, `sim/p3/isaac_replay.py` | `results/p3/` |
| P3 v2 | Finger spheres added to the collision model (`P3_COLLISION=fingers`) and everything rerun from data generation to replay; the robot-arm numbers in the report | `scripts/colab_p3v2/jobs/00~07` | `results/p3v2/` |

## 🏗 Architecture

```mermaid
flowchart LR
  IN["Scene after the change<br/>start, goal, obstacle"]
  CHK0["Check the existing path"]
  GEN["Candidate generator<br/>Conditional DDPM / DDIM (K)<br/>Two-head MLP, Single MLP<br/>Geometric planner / Lula RRT"]
  CHK["Common checker"]
  SEL["Return the shortest valid candidate"]
  BUD["Success if valid and latency within budget"]
  REP["Isaac Sim 5.1.0 physics replay (P3)"]
  IN --> CHK0 --> GEN --> CHK --> SEL --> BUD
  SEL --> REP
```

## 🛠 Tech Stack

| Role | Tools | Evidence in Repository |
|---|---|---|
| Models and training | `PyTorch` (DDPM/DDIM, MLPs, EMA) | `replan2d/models.py`, `replan2d/diffusion.py`, `replan2d/train.py`, `sim/p3/train_p3.py` |
| 2D environment and evaluation | `NumPy`, `matplotlib` | `replan2d/`, `scripts/` |
| Robot arm | Isaac Sim 5.1.0, Lula (RRT, collision spheres) | `sim/isaac_python.sh`, `sim/p3/`, `sim/p3/franka_descriptor_fingers.yaml` |
| P3 v2 runs | Google Colab job scripts | `scripts/colab_p3v2/` |
| Tests | `pytest` | `tests/` |
| Report | Python DOCX builder | `report/build.py`, `report/kr_docx.py`, `report/mono_docx.py` |

## 🗂 Project Structure

```text
genai-replan2d/
├── README.md / README.ko.md
├── docs/                  # research plan (plan_2026-11-21.docx/.txt), implementation specs (SPEC-E0.md, SPEC-E1.md)
├── notes/
│   └── experiment_log.md  # decisions, settings, results per stage, AI usage record
├── replan2d/              # 2D environment: checker, scene and demonstration generation, geometric planner, DDPM and MLP models, training, evaluation
├── scripts/               # 2D experiment runners (E0–E5), P3 training runner and analysis, report figures
│   └── colab_p3v2/        # P3 v2 Colab pipeline (jobs 00–07)
├── sim/                   # Isaac Sim launcher and smoke tests
│   └── p3/                # P3: Franka joint-space checker, scene and demonstration generation, training, evaluation, Isaac Sim replay and rendering
├── tests/                 # verification code written separately from the implementation (rational reference checker, hand-computed scenes)
├── results/               # per-stage result JSON, tables, figures; *_records.jsonl.gz are per-call raw records
│   ├── e0/ e1/ e2/ e3/ e4/ e4_diag/ e5/
│   └── p3/ p3v2/
└── report/                # report build: build.py, body_ko.json, kr_docx.py, mono_docx.py, figs/
```

In `report/`, `build.py` reads the table numbers from `results/` and checks the numbers in the text against the results, `body_ko.json` holds the report sentences, `kr_docx.py` is the Korean-style report design (it extends the monochrome base `mono_docx.py`), and `figs/` is generated by `scripts/report_figs.py`.

## 🚀 Quick Start

Run the verification code:

```sh
python -m pytest -q tests
```

P3 scripts run on Isaac Sim's kit python:

```sh
bash sim/isaac_python.sh <script>
```

## 📝 Reproducing

Checkpoints (`runs/`) and data (`data/`) are not uploaded because of their size. The data can be regenerated with `scripts/make_data.py` (2D) and `sim/p3/make_data.py` (P3). The runner of each stage is listed under [Scope](#-scope).

Paths inside the runners (`/workspace/mart_team2/...`) refer to the server used for the experiments. The exact commands and settings are in the "설정" (settings) entry of each stage in `notes/experiment_log.md`.

The report is built by `report/build.py` through a separate report kit that is not in this repository (`KMU_KIT`, default `~/Developer/kmu-report-template`). The build writes `report/out/final.docx` and a LibreOffice PDF used for the page-count and footer checks; the submitted PDF was exported from Microsoft Word. The student ID on the report cover comes from the `REPORT_STUDENT_ID` environment variable and is not stored in the repository.

## 🔒 What Is (Not) in Git

| Tracked in Git | Excluded from Git |
|---|---|
| Code (`replan2d/`, `scripts/`, `sim/`, `tests/`, `report/*.py`) | Checkpoints (`runs/`, `runs_local/`) |
| Results (`results/`, including the `*_records.jsonl.gz` raw call records) | Data (`data/`, regenerable) |
| Plan, specifications and experiment log (`docs/`, `notes/`) | Built report (`report/out/`) |
| Report sentences and figures (`report/body_ko.json`, `report/figs/`) | `codex_logs/`, `.venv/`, caches |

## 👤 Author

Maintained by [@mrpc2003](https://github.com/mrpc2003).

<div align="center">

<sub>Course assignment repository for Diffusion-based path replanning, holding the code, per-stage results and the report build.</sub>

</div>
