[English](README.md) | 한국어

<div align="center">

# 🤖 장애물 변화 후 경로 재계획

### 조건부 Diffusion의 다중 후보 생성과 계산 비용 분석

*국민대학교 생성형AI 개인 과제(Diffusion 자유 주제, 2026-11)입니다. 처음부터 학습한 조건부 DDPM이 경로 후보 K개를 만들고 공통 검사기를 통과한 최단 후보를 반환합니다. 2D 점 로봇과, 실제 로봇 대신 Isaac Sim 5.1.0의 Franka 7관절 팔에서 확인했습니다. 실험과 3쪽 보고서는 끝났고, 2026-11-21부터 비공개로 작업한 저장소를 2026-11-28에 공개했습니다.*

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Isaac_Sim-5.1.0-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="Isaac Sim 5.1.0" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest" />
</p>

<p>
  <img src="https://img.shields.io/badge/%ED%85%8C%EC%8A%A4%ED%8A%B8-85%EA%B0%9C_%ED%86%B5%EA%B3%BC-2E7D32?style=flat-square" alt="테스트 85개 통과" />
  <img src="https://img.shields.io/badge/test_%EB%B6%84%ED%95%A0-1%ED%9A%8C_%EC%8B%A4%ED%96%89-1F4E79?style=flat-square" alt="test 분할 1회 실행" />
  <img src="https://img.shields.io/badge/%EA%B3%BC%EC%A0%9C-%EC%83%9D%EC%84%B1%ED%98%95AI-555555?style=flat-square" alt="과제: 생성형AI" />
  <img src="https://img.shields.io/badge/License-Not_specified-lightgrey?style=flat-square" alt="License not specified" />
</p>

</div>

---

## 📑 목차

- [개요](#-개요)
- [결과](#-결과)
- [검증 기록](#-검증-기록)
- [구현 범위](#-구현-범위)
- [구조](#-구조)
- [기술 스택](#-기술-스택)
- [프로젝트 구조](#-프로젝트-구조)
- [Quick Start](#-quick-start)
- [재현 방법](#-재현-방법)
- [저장소에 넣은 것과 뺀 것](#-저장소에-넣은-것과-뺀-것)
- [Author](#-author)

## 🧭 개요

로봇이 따라가던 경로가 새 장애물에 막히면 현재 상태에서 목표까지 경로를 다시 잡아야 합니다. 시작점·목표·장애물을 조건으로 조건부 DDPM이 경로 후보 K개를 생성하고, 공통 검사기를 통과한 최단 후보를 반환합니다. 같은 계획 함수 안에서 단일 MLP, 두 후보(Two-head) MLP, 기존 계획기와 비교합니다. 2D 점 로봇에서 먼저 확인한 뒤 실제 로봇 대신 Isaac Sim 5.1.0의 Franka 7관절 팔(P3)에서 다시 확인했습니다.

생성하는 대상은 이미지가 아니라 경로 좌표(2D 경유점, 관절 공간 경로)입니다. 공개 사전학습 모델은 쓰지 않았습니다.

## 🎯 결과

100 ms 예산과 설정별 단축 예산 하나에서 잰 test 성공률(%)과 지연 중앙값(ms)입니다. Diffusion은 2D에서 DDPM 64단계 K=4(5 ms 열은 DDIM 16단계), 로봇 팔에서 DDIM 16단계 K=8입니다. 보고서의 표 1과 같으며 `report/build.py`가 `results/`에서 읽습니다.

| 방법 | 2D ID | 2D OOD | 2D ID 5 ms | 2D 지연 | 팔 ID | 팔 OOD | 팔 ID 20 ms | 팔 지연 |
|---|---|---|---|---|---|---|---|---|
| Diffusion | 98.6 | 93.6 | 97.9 | 12.8 | 100.0 | 99.8 | 100.0 | 7.6 |
| Two-head MLP | 91.6 | 66.3 | 91.6 | 0.56 | 98.8 | 95.5 | 98.8 | 3.9 |
| Single MLP | 39.6 | 28.7 | 39.6 | 0.34 | 17.3 | 21.3 | 17.3 | 3.9 |
| 기하 계획기 / Lula RRT | 100.0 | 100.0 | 100.0 | 0.67 | 99.2 | 98.8 | 26.4 | 22.0 |

2D test는 각 300장면, 로봇 팔 test는 각 500장면입니다.

로봇 팔에서 선택된 경로를 Isaac Sim 물리 재생으로 다시 돌린 대상은 Diffusion 998개(ID 500, OOD 498), RRT 990개(ID 496, OOD 494)입니다. 목표 2 cm 안 도착은 둘 다 99.2%, 무접촉은 99.8% 대 99.1%, 두 조건 동시 만족은 99.0% 대 98.3%입니다. 벽 각 면을 1 cm 키운 상자 기준 무접촉은 97.6% 대 78.6%입니다.

## 🧪 검증 기록

- 체크포인트와 추론 구성은 val에서만 고르고 동결한 뒤 test를 한 번만 실행했습니다. 2D와 P3 v1은 동결 계획을 커밋한 뒤, P3 v2(Colab)는 동결 계획의 sha256을 파일로 남기고 test 단계에서 그 값을 확인한 뒤 열었습니다.
- 수치는 학습 시드 3개 × 반복 평균, 구간은 장면 단위 bootstrap 95%입니다.
- 지연은 계획 함수 한 번(기존 경로 검사 → 후보 생성 → 전체 검사 → 최단 유효 후보 반환)의 벽시계 시간입니다. 시작 전과 선택 후 GPU를 동기화하고, 구성마다 워밍업 5회를 버립니다. 학습 모델은 GPU 한 장, Lula RRT는 같은 기기의 CPU 단일 스레드에서 잽니다.
- 시간 예산 성공은 "유효 경로를 반환했고 그 호출의 지연이 예산 이하"로 사후 분류합니다(RRT만 최대 8회·1000 ms 재시도).
- P3 v2 test 장면은 v1과 같은 생성 규칙·시드로 다시 만들었습니다. 충돌 모델이 바뀌어 test 500개 중 428개, OOD test 500개 중 484개가 v1과 같습니다(`scripts/p3_scene_overlap.py` → `results/p3v2/scene_overlap.json`).
- 동결 계획의 sha256(test 실행 시 `--plan-sha`로 확인):
  - 2D: `9302af4717415b7f44a2190373bd3f3681acb72f708d5b0736d9079f90dd7e84`
  - P3 v1: `5c66d685700f2946f77761911bffc18b715d17f24984846bdb9497961086d65d`
  - P3 v2: `37ffab64bdaec171a5215bbeba0e260e610deea9255f59e5b3fd7e35cfb755cf`
- `tests/`는 구현과 따로 쓴 검증 코드(유리수 기준 검사기, 손 계산 장면 포함)이며, 2026-11-28에 `python -m pytest -q tests`로 85개가 통과했습니다.
- `report/build.py`는 보고서 본문·캡션·표의 모든 소수·백분율·큰 정수를 `results/`에서 계산한 값과 코드 상수에 대조하고, 하나라도 다르면 빌드를 멈춥니다.

## ✨ 구현 범위

| 단계 | 내용 | 실행 | 결과 |
|---|---|---|---|
| E0 | 공통 검사기·장면·시범 검증 | `scripts/e0_check.py` | `results/e0/` |
| E1 | 학습 점검(과적합, 파일럿, 스케줄) | `scripts/e1_run.py`, `e1_extend.py` | `results/e1/` |
| E2 | 본 학습 40만 회(시드 11·29·47, EMA 0.999), val로 체크포인트 선택 | `scripts/e2_launch.sh` | `results/e2/` |
| E3 | val에서 예산별 추론 구성(S, K) 동결 | `scripts/e3_launch.sh` | `results/e3/frozen_plan.json` |
| E4 | ID·OOD test 1회 실행 | `scripts/e4_launch.sh <sha256>` | `results/e4/` |
| E5 | 역확산 중 방향·유효성이 정해지는 단계 | `scripts/e5_denoise.py` | `results/e5/` |
| P3 | Franka 관절 공간 재계획, Lula RRT 비교, Isaac Sim 물리 재생(첫 실행 v1) | `scripts/p3_train_all.sh`, `sim/p3/p3_exp.py`, `sim/p3/isaac_replay.py` | `results/p3/` |
| P3 v2 | 충돌 모델에 손가락 구를 넣고(`P3_COLLISION=fingers`) 데이터 생성부터 재생까지 다시 실행. 보고서의 로봇 팔 수치 | `scripts/colab_p3v2/jobs/00~07` | `results/p3v2/` |

## 🏗 구조

```mermaid
flowchart LR
  IN["장애물 변화 후 장면<br/>시작점, 목표, 장애물"]
  CHK0["기존 경로 검사"]
  GEN["후보 생성<br/>조건부 DDPM / DDIM (K개)<br/>Two-head MLP, Single MLP<br/>기하 계획기 / Lula RRT"]
  CHK["공통 검사기"]
  SEL["최단 유효 후보 반환"]
  BUD["유효하고 지연이 예산 이하면 성공"]
  REP["Isaac Sim 5.1.0 물리 재생 (P3)"]
  IN --> CHK0 --> GEN --> CHK --> SEL --> BUD
  SEL --> REP
```

## 🛠 기술 스택

| 역할 | 도구 | 저장소 근거 |
|---|---|---|
| 모델과 학습 | `PyTorch` (DDPM/DDIM, MLP, EMA) | `replan2d/models.py`, `replan2d/diffusion.py`, `replan2d/train.py`, `sim/p3/train_p3.py` |
| 2D 환경과 평가 | `NumPy`, `matplotlib` | `replan2d/`, `scripts/` |
| 로봇 팔 | Isaac Sim 5.1.0, Lula (RRT, 충돌 구) | `sim/isaac_python.sh`, `sim/p3/`, `sim/p3/franka_descriptor_fingers.yaml` |
| P3 v2 실행 | Google Colab 작업 스크립트 | `scripts/colab_p3v2/` |
| 테스트 | `pytest` | `tests/` |
| 보고서 | Python DOCX 생성기 | `report/build.py`, `report/kr_docx.py`, `report/mono_docx.py` |

## 🗂 프로젝트 구조

```text
genai-replan2d/
├── README.md / README.ko.md
├── docs/                  # 연구계획서(plan_2026-11-21.docx/.txt), 구현 명세(SPEC-E0.md, SPEC-E1.md)
├── notes/
│   └── experiment_log.md  # 결정 기록, 설정값, 단계별 결과, AI 사용 기록
├── replan2d/              # 2D 환경: 검사기, 장면·시범 생성, 기하 계획기, DDPM·MLP 모델, 학습, 평가
├── scripts/               # 2D 실험 실행기(E0~E5), P3 학습 실행기·분석, 보고서 그림
│   └── colab_p3v2/        # P3 v2 Colab 파이프라인(작업 00~07)
├── sim/                   # Isaac Sim 실행기와 스모크 테스트
│   └── p3/                # P3: Franka 관절 공간 검사기, 장면·시범 생성, 학습, 평가, Isaac Sim 재생·렌더
├── tests/                 # 구현과 따로 쓴 검증 코드(유리수 기준 검사기, 손 계산 장면 포함)
├── results/               # 단계별 결과 JSON·표·그림. *_records.jsonl.gz는 호출 단위 원자료
│   ├── e0/ e1/ e2/ e3/ e4/ e4_diag/ e5/
│   └── p3/ p3v2/
└── report/                # 보고서 생성: build.py, body_ko.json, kr_docx.py, mono_docx.py, figs/
```

`report/`에서 `build.py`는 표 수치를 `results/`에서 읽고 본문 숫자를 결과 값과 대조하며, `body_ko.json`은 본문 문장, `kr_docx.py`는 한국형 보고서 디자인(흑백 틀 `mono_docx.py`를 상속), `figs/`는 `scripts/report_figs.py`로 생성한 그림입니다.

## 🚀 Quick Start

검증 코드를 돌립니다.

```sh
python -m pytest -q tests
```

P3 스크립트는 Isaac Sim의 kit python에서 실행합니다.

```sh
bash sim/isaac_python.sh <script>
```

## 📝 재현 방법

체크포인트(`runs/`)와 데이터(`data/`)는 용량 때문에 올리지 않았습니다. 데이터는 `scripts/make_data.py`(2D)와 `sim/p3/make_data.py`(P3)로 다시 만들 수 있습니다. 단계별 실행기는 [구현 범위](#-구현-범위)에 있습니다.

실행기 안의 경로(`/workspace/mart_team2/...`)는 실험에 쓴 서버 기준이며, 정확한 명령과 설정은 `notes/experiment_log.md`의 단계별 "설정" 항목에 있습니다.

보고서는 이 저장소에 없는 별도 보고서 키트(`KMU_KIT`, 기본값 `~/Developer/kmu-report-template`)를 거쳐 `report/build.py`로 만듭니다. 빌드는 `report/out/final.docx`와 쪽수·꼬리말 점검용 LibreOffice PDF를 쓰며, 제출한 PDF는 Microsoft Word에서 내보냈습니다. 보고서 표지의 학번은 환경변수 `REPORT_STUDENT_ID`로 넣으며 저장소에는 두지 않습니다.

## 🔒 저장소에 넣은 것과 뺀 것

| Git에 넣은 것 | Git에서 뺀 것 |
|---|---|
| 코드(`replan2d/`, `scripts/`, `sim/`, `tests/`, `report/*.py`) | 체크포인트(`runs/`, `runs_local/`) |
| 결과(`results/`, 호출 단위 원자료 `*_records.jsonl.gz` 포함) | 데이터(`data/`, 다시 생성 가능) |
| 계획서·명세·실험 기록(`docs/`, `notes/`) | 빌드한 보고서(`report/out/`) |
| 보고서 문장과 그림(`report/body_ko.json`, `report/figs/`) | `codex_logs/`, `.venv/`, 캐시 |

## 👤 Author

관리: [@mrpc2003](https://github.com/mrpc2003).

<div align="center">

<sub>Diffusion 기반 경로 재계획 과제의 코드, 단계별 결과, 보고서 빌드를 담은 저장소입니다.</sub>

</div>
