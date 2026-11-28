# SPEC-E1: 데이터 분할, 조건부 DDPM, 기준선 모델, 학습과 생성

연구계획서(`docs/plan_2026-11-21.txt`) 4절·5절·6절을 구현한다. E0 모듈(`geometry`, `scene`, `demos`, `planner`)의 동작은 바꾸지 않는다. 시간 예산 평가(계획서 7.3절)는 이 문서의 범위가 아니다.

## 0. 작업 규칙

- 만들 파일: `replan2d/data.py`, `replan2d/diffusion.py`, `replan2d/models.py`, `replan2d/train.py`, `replan2d/evaluate.py`, `scripts/make_data.py`, `scripts/train.py`, `scripts/sample_eval.py`, `tests/test_e1.py`.
- 고칠 수 있는 파일: `replan2d/geometry.py`, `replan2d/scene.py`, `replan2d/demos.py`, `replan2d/planner.py`, `replan2d/io.py`, `replan2d/viz.py`. 여기서는 **동작을 바꾸지 않고** 읽기 쉽게만 고친다. 공개 함수마다 한국어 docstring(무엇을 계산하는지, 인자와 반환값)을 달고, 한 줄을 100자 이하로 나누고, `from .config import *`를 이름 나열로 바꾼다.
- 고치지 않을 파일: `docs/`, `README.md`, `.gitignore`, `tests/exact_ref.py`, `tests/handmade_scenes.py`, `tests/test_e0_independent.py`, `tests/test_e0.py`, `scripts/e0_check.py`, `results/`.
- `torch`, `numpy`만 쓴다(그림은 `matplotlib`). 네트워크 접속, 패키지 설치, git commit, 저장소 밖 쓰기를 하지 않는다.
- 새 코드의 공개 함수에는 한국어 docstring을 단다. 식의 각 항이 어떤 텐서인지 주석으로 적는다. 한 줄 100자 이하.
- 테스트 명령: `MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl .venv/bin/python -m pytest -q tests`. 기존 테스트 42개도 모두 통과해야 한다.
- 이 저장소의 `.venv`에는 CPU용 torch가 있다. 코드는 `device` 인자를 받아 CPU와 CUDA 양쪽에서 돌아야 한다.

## 1. 데이터 (`replan2d/data.py`, `scripts/make_data.py`)

### 1.1 분할 정의

```python
SPLIT_SPECS = {
    # 이름:      양쪽 장면 수, 위·아래 쌍 수, 폭 범위, 시드 시작값
    "pilot":     dict(n_both=100,  n_pair=50,  regime="id",  seed_base=1_000_000),
    "pilot_val": dict(n_both=50,   n_pair=25,  regime="id",  seed_base=2_000_000),
    "train":     dict(n_both=1000, n_pair=500, regime="id",  seed_base=3_000_000),
    "val":       dict(n_both=150,  n_pair=75,  regime="id",  seed_base=4_000_000),
    "id_test":   dict(n_both=150,  n_pair=75,  regime="id",  seed_base=5_000_000),
    "ood_test":  dict(n_both=150,  n_pair=75,  regime="ood", seed_base=6_000_000),
}
PAIR_SEED_OFFSET = 500_000

def build_split(name) -> tuple[list[Scene], list[Demo], dict]
    # 양쪽 장면 i (0 <= i < n_both):
    #   generate_scene(seed_base + i, "both", regime, scene_id=f"{name}-both-{i:04d}", split=name)
    # 쌍 j (0 <= j < n_pair):
    #   up   = generate_scene(seed_base + PAIR_SEED_OFFSET + j, "up_only", regime,
    #                         scene_id=f"{name}-up-{j:04d}", split=name,
    #                         parent_scene_id=f"{name}-pair-{j:04d}")
    #   down = mirror_scene(up, scene_id=f"{name}-down-{j:04d}")
    # 장면 순서: 양쪽 전부 → (up 0, down 0, up 1, down 1, ...)
    # 시범: 장면마다 make_demos(scene) 4개. 시범 순서는 장면 순서를 따른다
    # stats: 유형별 장면 수, 유형별 generation_attempt 합·평균·최대,
    #        min_corridor_gap의 최소·중앙·최대, 시범 generation_attempt 합,
    #        시범 길이의 최소·중앙·최대(쪽별)
```

`scripts/make_data.py --splits pilot pilot_val --out data`는 분할마다 `data/<name>/scenes.jsonl`, `data/<name>/demos.jsonl`을 쓰고, `data/manifest.json`에 분할별 `sha256`(두 파일), `stats`, `SPLIT_SPECS` 값, `replan2d.config`의 상수 전체, git revision(`git rev-parse --short HEAD`, 실패하면 `"unknown"`)을 남긴다. 이미 있는 manifest에는 해당 분할 항목만 갱신한다. 같은 명령을 두 번 돌리면 파일 해시가 같아야 한다.

### 1.2 정규화와 텐서

```python
def norm(x)    # 2 * x - 1
def denorm(z)  # (z + 1) / 2

def scene_condition(scene) -> np.ndarray   # (8,) float64
    # norm([hand_x, hand_y, goal_x, goal_y, xmin, ymin, xmax, ymax])  (obstacle_after 기준)

def path_to_z(path16) -> np.ndarray        # (28,) float64
    # 안쪽 14점(1..14번)을 norm한 뒤 [x1, y1, x2, y2, ...] 순서로 편다

def z_to_path(z, hand, goal) -> np.ndarray # (16, 2) float64
    # denorm한 14점 앞뒤에 hand, goal 원래 좌표를 그대로 붙인다(정규화 왕복 없이 비트 보존)
    # z에 NaN/Inf가 있어도 그대로 둔다. 좌표를 자르지 않는다(clip 금지)

class DemoSet:
    # scenes: list[Scene], demos_by_scene: 장면별 Demo 리스트
    # cond: torch.float32 (N, 8), z: torch.float32 (N, D, 28), side: torch.int64 (N, D)
    #   side는 0 = up, 1 = down. D는 장면당 시범 수(4). 장면마다 D가 다르면 ValueError
    def __init__(self, scenes, demos)
    def subset(self, scene_indices) -> "DemoSet"
    def sample_batch(self, batch_size, generator) -> tuple[Tensor, Tensor, Tensor]
        # 장면을 균등하게(복원 추출) 뽑고, 그 장면 안에서 시범을 균등하게 뽑는다
        # generator는 CPU torch.Generator. 반환 (cond (B, 8), z (B, 28), side (B,)), 모두 CPU
    def all_pairs(self) -> tuple[Tensor, Tensor, Tensor]
        # 모든 (장면, 시범) 쌍. (cond (N*D, 8), z (N*D, 28), side (N*D,))

def load_split(dir_path) -> tuple[list[Scene], list[Demo]]
```

## 2. 확산 과정 (`replan2d/diffusion.py`)

기호: z₀는 정규화한 안쪽 좌표 28차원, c는 조건 8차원. 확산 단계 t = 1..T를 코드에서는 `t_idx = t − 1` (0..T−1)로 쓴다. t는 확산 단계이고 로봇 이동 시간과 무관하다.

```python
@dataclass(frozen=True)
class Schedule:
    T: int
    betas: torch.Tensor        # (T,) float64, betas[i] = β_{i+1}
    alphas: torch.Tensor       # 1 - betas
    alpha_bars: torch.Tensor   # cumprod(alphas), alpha_bars[i] = ᾱ_{i+1}

def cosine_schedule(T=64, s=0.008, max_beta=0.999) -> Schedule
    # f(u) = cos²( ((u / T) + s) / (1 + s) · π / 2 ),  u = 0..T
    # β_t = min(1 − f(t) / f(t − 1), max_beta),  t = 1..T
    # float64로 계산한다

def q_sample(z0, t_idx, eps, sched) -> Tensor
    # z_t = sqrt(ᾱ_t) · z0 + sqrt(1 − ᾱ_t) · eps.   t_idx: int64 (B,)

def predict_z0(z_t, t_idx, eps_hat, sched) -> Tensor
    # ẑ0 = (z_t − sqrt(1 − ᾱ_t) · eps_hat) / sqrt(ᾱ_t)

def noise_loss(model, z0, cond, t_idx, eps, sched) -> Tensor
    # mean( (eps − model(q_sample(z0, t_idx, eps), t_idx, cond))² )  스칼라

def ddpm_step(z_t, t_idx: int, eps_hat, noise, sched) -> Tensor
    # 평균 μ = (z_t − β_t / sqrt(1 − ᾱ_t) · eps_hat) / sqrt(α_t)
    # 분산 σ² = β_t · (1 − ᾱ_{t−1}) / (1 − ᾱ_t),  ᾱ_0 = 1  (고정 posterior variance)
    # z_{t−1} = μ + σ · noise.  t_idx == 0이면 noise를 더하지 않는다

def ddim_timesteps(T, S) -> list[int]
    # T % S != 0이면 ValueError. stride = T // S
    # [stride * (S − 1), ..., stride * 1, 0]  (내림차순, 길이 S)
    # 예: T=64, S=8 → [56, 48, 40, 32, 24, 16, 8, 0]

def ddim_step(z_t, t_idx: int, prev_idx: int, eps_hat, sched) -> Tensor
    # η = 0.  ẑ0 = predict_z0(...)
    # z_prev = sqrt(ᾱ_prev) · ẑ0 + sqrt(1 − ᾱ_prev) · eps_hat
    # prev_idx == −1이면 ᾱ_prev = 1 (즉 ẑ0를 돌려준다)

@torch.no_grad()
def sample_ddpm(model, cond, z_start, step_noise, sched, start_idx=None, return_trajectory=False)
    # cond (B, 8), z_start (B, 28), step_noise (T, B, 28)
    # start_idx 기본값 T − 1. t_idx = start_idx, ..., 0 순서로 ddpm_step을 적용한다
    # t_idx 단계에서 쓰는 noise는 step_noise[t_idx] (step_noise[0]은 쓰이지 않는다)
    # 반환 z_0 (B, 28). return_trajectory=True이면 (z_0, traj),
    #   traj는 단계마다 dict(t_idx=..., z_t=..., z0_hat=...) (CPU 텐서)

@torch.no_grad()
def sample_ddim(model, cond, z_start, sched, S, return_trajectory=False)
    # ddim_timesteps(T, S)를 따라 ddim_step을 S번 적용한다. 마지막 단계의 prev_idx는 −1
    # z_start는 N(0, I) 표본으로 본다
```

- 모델 호출 규약: `model(z_t, t_idx, cond)`, `t_idx`는 int64 `(B,)`.
- 스케줄 상수는 float64로 두고, 계산할 때 `z_t`의 dtype과 device로 맞춘다.
- 샘플링 중 좌표를 자르지 않는다.

## 3. 모델 (`replan2d/models.py`)

```python
def sinusoidal_embedding(t_idx, dim=32, max_period=10000.0) -> Tensor   # (B, dim)
    # half = dim // 2,  freqs = exp(−ln(max_period) · arange(half) / half)
    # cat([sin(t_idx[:, None] · freqs), cos(t_idx[:, None] · freqs)], dim=1)

class NoisePredictor(nn.Module):
    # __init__(z_dim=28, cond_dim=8, time_dim=32, hidden=256)
    # 입력 cat([z_t, cond, sinusoidal_embedding(t_idx, time_dim)]) → 68차원
    # Linear(68, 256) SiLU Linear(256, 256) SiLU Linear(256, 256) SiLU Linear(256, 28)
    # forward(z_t, t_idx, cond) -> (B, 28)

class SingleMLP(nn.Module):
    # Linear(8, 256) SiLU Linear(256, 256) SiLU Linear(256, 256) SiLU Linear(256, 28)
    # forward(cond) -> (B, 28)

class TwoHeadMLP(nn.Module):
    # 몸통: Linear(8, 256) SiLU Linear(256, 256) SiLU Linear(256, 256) SiLU
    # 머리 2개: Linear(256, 28) × 2.  0번 = up, 1번 = down
    # forward(cond) -> (B, 2, 28)

def build_model(kind) -> nn.Module     # "ddpm" | "single" | "twohead"
def count_parameters(model) -> int
```

## 4. 학습 (`replan2d/train.py`, `scripts/train.py`)

```python
@dataclass
class TrainConfig:
    kind: str                 # "ddpm" | "single" | "twohead"
    seed: int
    updates: int = 5000
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    T: int = 64
    log_every: int = 50
    ckpt_every: int = 500

def compute_loss(kind, model, cond, z, side, sched=None, t_idx=None, eps=None) -> Tensor
    # ddpm:    noise_loss(model, z, cond, t_idx, eps, sched)
    # single:  mean((model(cond) − z)²)
    # twohead: out = model(cond); 표본마다 side에 해당하는 머리만 골라 mean((선택 출력 − z)²)

def validation_loss(kind, model, val_set, sched, device, seed=12345) -> dict
    # val_set.all_pairs() 전체에 대한 손실. ddpm은 seed로 고정한 CPU generator에서
    # t_idx(균등)와 eps를 뽑아 매번 같은 값을 쓴다
    # ddpm이면 {"loss": 전체 평균, "loss_by_t": 길이 T 리스트(해당 t 표본이 없으면 None)}
    # 나머지는 {"loss": ...}

def train(config, train_set, out_dir, device="cpu", val_set=None) -> dict
    # torch.manual_seed(config.seed)로 모델을 초기화한다
    # CPU torch.Generator(seed=config.seed) 하나로 배치·t_idx·eps를 뽑은 뒤 device로 옮긴다
    #   (순서: sample_batch → t_idx = randint(0, T, (B,)) → eps = randn(B, 28). ddpm이 아니면 뒤 둘은 생략)
    # AdamW(lr, weight_decay), FP32, 학습률 스케줄 없음, EMA 없음
    # log_every마다 train_log.jsonl에 {"update", "loss"} (loss는 직전 log_every개의 평균)
    # ckpt_every마다와 마지막에 ckpt_{update:06d}.pt 저장:
    #   {"model": state_dict, "config": asdict(config), "update": update}
    #   같은 시점에 val_set이 있으면 val_log.jsonl에 {"update", **validation_loss(...)}
    # 마지막에 last.pt(마지막 체크포인트와 같은 내용)와 summary.json 저장:
    #   config, 파라미터 수, 학습 시간(초), device 이름, torch 버전, 최종 train/val loss,
    #   generator 상태를 담은 rng_state.pt 경로
    # 반환값은 summary dict

def load_checkpoint(path, device="cpu") -> tuple[nn.Module, dict]   # (eval 모드 모델, 저장된 dict)
```

`scripts/train.py --kind ddpm --train data/pilot --val data/pilot_val --seed 11 --updates 5000 --out runs/pilot/ddpm_s11 --device cuda:0 [--ckpt-every 500] [--scene-limit N]`. `--scene-limit N`은 학습 분할의 앞 N개 장면만 쓴다(과적합 점검용).

## 5. 생성과 판정 (`replan2d/evaluate.py`, `scripts/sample_eval.py`)

시간 측정 없이 후보를 만들고 공통 검사기로 판정한다.

```python
def candidate_noise(eval_seed, scene_id, repeat, candidate_id, T=64, z_dim=28)
    # rng = np.random.default_rng([eval_seed, zlib.crc32(scene_id.encode()), repeat, candidate_id])
    # z_start = rng.standard_normal(z_dim), step_noise = rng.standard_normal((T, z_dim))  (이 순서)
    # float32로 바꿔 (z_start, step_noise)를 돌려준다. 후보마다 난수 흐름이 독립이다

def generate_candidates(kind, model, scenes, K, *, sampler="ddpm", S=64, sched=None,
                        eval_seed=0, repeat=0, device="cpu") -> np.ndarray   # (N, K, 16, 2) float64
    # ddpm: 후보 k의 난수는 candidate_noise(eval_seed, scene_id, repeat, k).
    #       sampler "ddpm"이면 sample_ddpm(S는 무시, T단계), "ddim"이면 sample_ddim(S단계, step_noise 미사용)
    #       장면 × 후보를 한 배치로 묶어도 된다. 결과는 z_to_path로 경로로 바꾼다
    # single:  K == 1만 허용. twohead: K == 2만 허용(후보 0 = up 머리, 1 = down 머리)

def judge_scene(scene, cand_paths) -> dict
    # 후보마다 check_path(start=hand, goal=goal), route_side, path_length
    # 후보 태그(여러 개 가능): "nonfinite", "table", "obstacle", "shape", "endpoint",
    #   "blocked_side"(route_side가 "up"/"down"인데 scene.feasible_sides에 없음), "mixed_side"
    # 선택: 유효 후보 중 길이가 가장 짧은 것, 길이 차가 1e-12 이하면 candidate_id가 작은 것
    # 반환: scene_id, scene_type, K, cand_valid[K], cand_tags[K], cand_side[K], cand_length[K],
    #       selected(없으면 None), success, selected_side, selected_length,
    #       valid_sides(유효 후보의 쪽 집합을 정렬한 리스트),
    #       both_sides_covered(유효 후보에 up과 down이 모두 있음),
    #       same_side_repeat(K >= 2이고 모든 후보의 route_side가 같음)

def summarize(results) -> dict
    # 전체와 scene_type별: n_scenes, success_rate, candidate_valid_rate,
    #   tag_counts(후보 태그별 개수), cand_side_counts,
    #   both_sides_covered_rate(scene_type == "both"인 장면만), same_side_repeat_rate
```

`scripts/sample_eval.py --ckpt runs/.../last.pt --data data/pilot_val --sampler ddpm --S 64 --K 4 --eval-seed 0 --repeat 0 --device cuda:0 --out out.json`은 `{"args", "summary", "scenes": [judge_scene 결과...]}`를 쓴다. `--save-paths`를 주면 같은 이름의 `.npy`에 후보 경로 `(N, K, 16, 2)`를 저장한다.

## 6. 테스트 (`tests/test_e1.py`)

- `build_split("pilot")`: 장면 200개(양쪽 100, up 50, down 50), 시범 800개, 쌍의 `parent_scene_id` 일치, 분할 사이 `scene_seed` 겹침 없음(`SPLIT_SPECS` 전체에서 시드 범위 계산), 두 번 만들면 같은 결과.
- 정규화 왕복: `z_to_path(path_to_z(p), hand, goal)`이 p와 1e-12 이내, 끝점은 비트 단위로 같음.
- `cosine_schedule`: 길이 64, 0 < β ≤ 0.999, ᾱ 단조 감소, 마지막 β = 0.999.
- `q_sample` / `predict_z0`: 참 eps를 넣으면 z0가 1e-5 이내로 복원.
- `ddim_timesteps(64, 8) == [56, 48, 40, 32, 24, 16, 8, 0]`, `ddim_timesteps(64, 10)`은 ValueError.
- `sample_ddpm`, `sample_ddim`: 출력 형상, 같은 난수면 같은 결과, `return_trajectory` 길이.
- 모델 출력 형상과 파라미터 수(`NoisePredictor` 156,444개, `SingleMLP` 141,084개, `TwoHeadMLP` 148,280개).
- `train`: CPU에서 60회 갱신, 장면 8개로 세 모델 모두 예외 없이 돌고 파일이 생김. 같은 시드로 두 번 돌리면 `last.pt`의 가중치가 같음.
- `generate_candidates` + `judge_scene` + `summarize`: 형상과 키, `single`에 K=2를 주면 ValueError.
