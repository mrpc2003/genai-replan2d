# SPEC-E0: 2D 환경, 공통 검사기, 시범 변환

연구계획서(`docs/plan_2026-11-21.txt`) 3절·4절·6절의 기하 부분을 구현한다. 확산 모델과 학습 코드는 이 문서의 범위가 아니다.

## 0. 작업 규칙

- 만들 파일: `replan2d/__init__.py`, `replan2d/config.py`, `replan2d/geometry.py`, `replan2d/scene.py`, `replan2d/demos.py`, `replan2d/planner.py`, `replan2d/io.py`, `replan2d/viz.py`, `tests/test_*.py`.
- 고치지 않을 파일: `docs/` 전체, `README.md`, `.gitignore`.
- Python 3.12, `numpy`만 쓴다. `viz.py`만 `matplotlib`을 쓴다. `torch`는 쓰지 않는다.
- 네트워크 접속, 패키지 설치, git commit, 저장소 밖 쓰기를 하지 않는다.
- 모든 함수는 float64로 계산하고 전역 난수를 쓰지 않는다. 난수는 인자로 받은 `numpy.random.Generator`만 쓴다.
- docstring과 주석은 짧은 한국어로 쓴다. 식별자는 영어로 쓴다.
- 테스트 명령: `MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl .venv/bin/python -m pytest -q tests`
- 끝나면 바뀐 파일 목록과 테스트 결과를 보고한다.

## 1. 상수 (`replan2d/config.py`)

| 이름 | 값 | 뜻 |
|---|---|---|
| `R` | 0.02 | 이동체(원) 반지름 |
| `TOL` | 1e-7 | 수치 허용값. 이 거리 안이면 접촉으로 본다 |
| `H` | 16 | 경로 점 수(시작·목표 포함) |
| `DELTA` | 0.005 | 경유점 기본 여유. 기하 계획기는 이 값 고정, 시범은 최소값 |
| `TEACHER_MARGIN_MAX` | 0.02 | 시범 여유 상한 |
| `CORRIDOR_FRAC` | 0.45 | 시범 여유 상한 = min(0.02, 0.45 × 통로 간격) |
| `MIN_GAP` | 0.02 | 장면 생성 규칙의 최소 통로 간격 |
| `HAND_X` | (0.08, 0.22) | 현재 위치 x 범위 |
| `GOAL_X` | (0.78, 0.92) | 목표 x 범위 |
| `HAND_GOAL_Y` | (0.20, 0.80) | 현재 위치·목표 y 범위 |
| `OBS_CX` | (0.45, 0.55) | 장애물 중심 x 범위 |
| `OBS_W_ID` | (0.12, 0.22) | 장애물 가로 폭, ID |
| `OBS_W_OOD` | (0.26, 0.34) | 장애물 가로 폭, OOD |
| `BOTH_H` | (0.20, 0.60) | 양쪽 우회 장면의 장애물 높이 |
| `ONE_SIDE_H` | (0.35, 0.94) | 한쪽 우회 장면의 장애물 높이 |
| `PARK_DY` | 1.5 | 교란 전 장애물을 작업 영역 밖에 둘 때의 y 이동량 |
| `ENDPOINT_EPS` | 1e-12 | 시작·목표 보존 확인 허용값 |

작업 영역은 [0, 1] × [0, 1]이다. 장애물은 `[xmin, ymin, xmax, ymax]` 길이 4 배열이다. 점은 `[x, y]`, 경로는 `(N, 2)` 배열이다.

## 2. 공통 충돌 모델 (`replan2d/geometry.py`)

원의 충돌을 다음 두 가지로 근사한다.

- 축소 테이블: 중심이 있을 수 있는 영역은 [R, 1 − R] × [R, 1 − R].
- 팽창 장애물: `[xmin − R, ymin − R, xmax + R, ymax + R]`.

접촉은 무효다. TOL 안쪽은 접촉으로 본다.

```python
def inflate(obs) -> np.ndarray
    # 팽창 장애물 [xmin-R, ymin-R, xmax+R, ymax+R]

def point_in_table(p) -> bool
    # 유한하고, R + TOL < x < 1 - R - TOL 이며 y도 같다(엄격 부등호)

def segment_hits_rect(p, q, rect, tol=TOL) -> bool
    # 선분 pq가 닫힌 직사각형 rect를 각 변에서 tol만큼 키운 영역과 만나면 True
    # slab(Liang–Barsky) 방법. p == q이면 그 점이 영역 안에 있는지로 판정
    # p, q에 NaN/Inf가 있으면 True

@dataclass(frozen=True)
class PathCheck:
    valid: bool
    reasons: tuple[str, ...]      # 부분집합: "shape", "nonfinite", "endpoint", "table", "obstacle"
    first_bad_segment: int | None # 장애물과 만난 첫 선분 번호(0부터), 없으면 None
    bad_points: tuple[int, ...]   # 테이블 밖 점 번호

def check_path(path, obs, start=None, goal=None, n_points=H) -> PathCheck
    # 순서: shape → nonfinite → endpoint → table → obstacle
    # shape: (n_points, 2)가 아니면 ("shape",)만 돌려주고 끝. n_points=None이면 (N>=2, 2)를 허용
    # nonfinite: NaN/Inf가 있으면 ("nonfinite",)만 돌려주고 끝
    # endpoint: start가 주어지고 max|path[0]-start| > ENDPOINT_EPS이면 추가. goal도 같다
    # table: point_in_table이 False인 점이 하나라도 있으면 추가
    # obstacle: N-1개 선분 중 segment_hits_rect(.., inflate(obs))가 True인 것이 있으면 추가
    # valid = reasons가 비었을 때

def path_valid(path, obs, start=None, goal=None, n_points=H) -> bool

def path_length(path) -> float                 # 선분 길이의 합

def segment_rect_distance(p, q, rect) -> float # 선분과 닫힌 직사각형의 유클리드 거리. 만나면 0.0

def min_clearance(path, obs) -> float
    # min( 모든 선분과 팽창 장애물의 유클리드 거리,
    #      모든 점의 축소 테이블 경계까지 거리 min(x-R, 1-R-x, y-R, 1-R-y) )
    # 테이블 밖이면 음수가 나올 수 있다

def corridor_gaps(obs) -> tuple[float, float]
    # (gap_up, gap_down) = ((1 - R) - (ymax + R), (ymin - R) - R)

def route_side(path, obs) -> str
    # 장애물 중심의 수직선 x = (xmin+xmax)/2 와 경로가 만나는 점들의 y로 판정
    # 교점 y > 장애물 중심 y 이면 up, 아니면 down
    # 모든 교점이 up이면 "up", 모두 down이면 "down", 섞이면 "mixed", 교점이 없으면 "none"
    # 선분이 수직선 위에 놓이면(px == qx == cx) 두 끝점을 교점으로 본다
    # 무효 경로에도 값을 돌려준다
```

테이블 영역이 볼록하므로 선분의 테이블 판정은 양 끝점 검사로 충분하다.

## 3. 장면 (`replan2d/scene.py`)

```python
@dataclass
class Scene:
    scene_id: str
    parent_scene_id: str
    split: str
    scene_type: str            # "both" | "up_only" | "down_only" | "nominal_valid" | "infeasible" | "handmade"
    scene_seed: int
    hand_xy: list[float]
    goal_xy: list[float]
    obstacle_before: list[float]
    obstacle_after: list[float]
    nominal_path: list[list[float]]   # 16 x 2
    feasible_sides: list[str]         # ["up", "down"]의 부분집합, 이 순서
    min_corridor_gap: float           # feasible_sides의 간격 중 최소. 없으면 max(gap_up, gap_down)
    width_regime: str                 # "id" | "ood"
    nominal_blocked: bool
    generation_attempt: int
    def to_dict(self) -> dict
    @staticmethod
    def from_dict(d) -> "Scene"

def straight_path(a, b, n=H) -> np.ndarray
    # a에서 b까지 등간격 n점. 첫 점과 끝 점은 a, b와 비트 단위로 같다

def feasible_sides(obs) -> list[str]
    # gap >= MIN_GAP - TOL 인 쪽. 순서는 ["up", "down"]

def make_scene(hand, goal, obs_after, *, scene_id, split, scene_type, scene_seed=0,
               parent_scene_id=None, width_regime="id", generation_attempt=1) -> Scene
    # nominal_path = straight_path(hand, goal)
    # obstacle_before = obs_after를 y 방향으로 +PARK_DY 옮긴 것
    # nominal_blocked = not path_valid(nominal_path, obs_after, hand, goal)
    # parent_scene_id가 None이면 scene_id를 쓴다
    # 검증 없이 주어진 좌표 그대로 만든다(수작업 장면용)

def sample_raw(rng, scene_type, width_regime) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    # (hand, goal, obs) 한 번 뽑기. 수락 판정은 하지 않는다
    # 뽑는 순서를 고정한다: hand_x, hand_y, goal_x, goal_y, cx, width, height, (both만) ymin
    # 모두 균등분포 rng.uniform(lo, hi)
    # both:    height ~ BOTH_H, ymin ~ U[2R + MIN_GAP, 1 - 2R - MIN_GAP - height]
    # up_only: height ~ ONE_SIDE_H, ymin = 0.0, ymax = height
    # 그 외 scene_type은 ValueError

def is_accepted(hand, goal, obs, scene_type) -> bool
    # hand, goal이 point_in_table이고 팽창 장애물(tol 포함) 밖
    # 직선 경로가 막힘(nominal_blocked)
    # both: feasible_sides == ["up", "down"],  up_only: feasible_sides == ["up"]

def generate_scene(scene_seed, scene_type, width_regime, *, scene_id, split,
                   parent_scene_id=None, max_attempts=10000) -> Scene
    # rng = np.random.default_rng(scene_seed)
    # 같은 rng에서 sample_raw를 반복해 is_accepted인 첫 표본으로 make_scene
    # generation_attempt = 시도 횟수(1부터). max_attempts를 넘으면 RuntimeError
    # scene_type은 "both" 또는 "up_only"만 허용

def mirror_scene(scene, *, scene_id, scene_type="down_only") -> Scene
    # y -> 1 - y 대칭. hand, goal, obstacle_after를 뒤집어 make_scene으로 다시 만든다
    # 장애물: [xmin, 1 - ymax, xmax, 1 - ymin]
    # parent_scene_id, split, scene_seed, width_regime, generation_attempt은 원본과 같다
```

## 4. 시범 (`replan2d/demos.py`)

```python
def corner_waypoints(obs, side, margin) -> tuple[np.ndarray, np.ndarray]
    # 팽창 장애물을 margin만큼 더 키운 직사각형의 모서리 두 개 (A=왼쪽, B=오른쪽)
    # up:   A = (xmin - R - margin, ymax + R + margin), B = (xmax + R + margin, ymax + R + margin)
    # down: A = (xmin - R - margin, ymin - R - margin), B = (xmax + R + margin, ymin - R - margin)

def side_route(hand, goal, obs, side, margin) -> np.ndarray | None
    # 후보 꼭짓점 열(이 순서): [s, g], [s, A, g], [s, B, g], [s, A, B, g]
    # 후보가 유효하려면 check_path(n_points=None)를 통과하고 route_side == side
    # 유효 후보 중 길이가 가장 짧은 것. 길이 차가 1e-12 이하면 앞 순서
    # 유효 후보가 없으면 None

def resample_polyline(vertices, n=H) -> np.ndarray
    # 1) 연속 중복점 제거(완전히 같은 좌표)
    # 2) 꼭짓점 수 nv가 2 이상 n 이하가 아니면 ValueError
    # 3) 남는 점 E = n - nv 를 선분 길이에 비례해 나눈다(최대 잔여법: 몫의 내림값을 주고
    #    남은 개수를 소수부가 큰 선분부터 하나씩. 소수부 차가 1e-12 이하면 앞 선분 먼저)
    # 4) 선분에 k개가 배정되면 a + (b - a) * j/(k+1), j = 1..k
    # 5) 원래 꼭짓점은 비트 단위로 보존한다. 결과는 정확히 (n, 2)

def margin_range(obs, side) -> tuple[float, float]
    # (DELTA, min(TEACHER_MARGIN_MAX, CORRIDOR_FRAC * gap_side))
    # 상한이 DELTA보다 작으면 ValueError

@dataclass
class Demo:
    scene_id: str
    path_id: int
    route_side: str
    teacher_margin: float
    path_16: list[list[float]]
    length: float
    min_clearance: float
    generation_attempt: int
    def to_dict(self) -> dict
    @staticmethod
    def from_dict(d) -> "Demo"

def make_demos(scene, n_per_scene=4, max_attempts=100) -> list[Demo]
    # feasible_sides가 두 쪽이면 up 2개, down 2개(n_per_scene // 2씩). 한쪽이면 그 쪽 n_per_scene개
    # 쪽마다 margin_range를 k등분하고(k = 그 쪽 시범 수) 구간마다 균등분포로 margin 하나를 뽑는다
    # rng = np.random.default_rng([scene.scene_seed, 1]). 뽑는 순서: up 구간 0..k-1, 그다음 down 구간 0..k-1
    # 대칭 장면(down_only)은 쪽 이름만 바뀌고 같은 margin이 나와야 하므로
    #   한쪽 장면에서는 쪽에 관계없이 같은 순서로 뽑는다
    # 경로 = resample_polyline(side_route(...)). check_path(start=hand, goal=goal)를 통과해야 한다
    # 실패하면 같은 구간에서 다시 뽑는다(generation_attempt 증가). max_attempts를 넘으면 RuntimeError
    # path_id는 0부터. 순서: up 먼저, 그다음 down. 쪽 안에서는 구간 순서
    # feasible_sides가 비면 빈 리스트
```

## 5. 기하 계획기 (`replan2d/planner.py`)

```python
@dataclass
class PlanResult:
    success: bool
    path_16: np.ndarray | None
    vertices: np.ndarray | None   # 재표본화 전 꼭짓점 열
    length: float                 # 실패면 inf
    side: str                     # route_side 값, 실패면 "none"

def plan_geometric(hand, goal, obs, margin=DELTA) -> PlanResult
    # 노드: 0 = hand, 1 = goal, 2..5 = 팽창 장애물을 margin만큼 키운 직사각형의 네 모서리
    #       (왼아래, 오른아래, 왼위, 오른위 순). point_in_table이 아닌 모서리는 뺀다
    # 간선: 두 노드를 잇는 선분이 check_path(n_points=None)를 통과하면 연결, 가중치는 유클리드 길이
    # Dijkstra로 hand → goal 최단 경로. 거리가 같으면 노드 번호가 작은 쪽
    # 결과 꼭짓점 열을 resample_polyline으로 16점으로 바꾸고 check_path(start, goal)로 다시 확인
    # 경로가 없거나 재확인에 실패하면 success=False
```

이 계획기의 "최단"은 위 여섯 노드로 만든 가시성 그래프 안에서의 최단이다.

## 6. 입출력과 그림 (`replan2d/io.py`, `replan2d/viz.py`)

```python
def write_jsonl(path, records: Iterable[dict]) -> None   # 줄바꿈 "\n", ensure_ascii=False, 부모 폴더 생성
def read_jsonl(path) -> list[dict]
def sha256_file(path) -> str

def plot_scene(ax, scene, paths=None, labels=None, colors=None, show_nominal=True, title=None) -> None
    # 테이블 테두리, 축소 테이블(점선), 장애물(채움), 팽창 장애물(점선),
    # 현재 위치(원)와 목표(별), nominal_path(회색 점선), paths 각각(점 표시 포함)
    # 축 범위 [0, 1], 가로세로 비율 1
```

## 7. 테스트 (`tests/`)

pytest로 쓴다. 최소한 다음을 확인한다.

- `segment_hits_rect`: 끝점은 밖이고 선분만 가로지르는 경우, 팽창 모서리에 정확히 닿는 경우(True), 모서리에서 0.5 × TOL 떨어진 경우(True), 2 × TOL 떨어진 경우(False), 변 위에 겹쳐 놓인 선분(True), 길이 0 선분, NaN.
- `check_path`: 이유별 판정, 시작·목표 보존, 테이블 경계 접촉(무효)과 2 × TOL 안쪽(유효).
- `resample_polyline`: 점 수 16, 꼭짓점 비트 보존, 중복점 제거, 꼭짓점 17개 이상이면 오류, 길이 비례 배정.
- `generate_scene`: 같은 시드면 같은 장면, 수락 조건 충족, `both`와 `up_only` 각각 200개 시드에서 예외 없음.
- `mirror_scene`: 두 번 뒤집으면 원래 좌표(1e-12 이내), `feasible_sides`가 `["down"]`.
- `make_demos`: 시범 수와 쪽 배분, 모든 시범이 `check_path` 통과, 대칭 장면의 margin이 원본과 같음.
- `plan_geometric`: 임의 장면 200개에서 성공하고 결과가 유효, 계획기 경로 길이 ≤ 같은 장면 모든 시범 길이 + 1e-9.
- `plot_scene`: 그림 한 장을 예외 없이 저장.
