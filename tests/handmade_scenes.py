"""E0 수작업 장면 12개와 손으로 계산한 기대 판정.

R = 0.02. 팽창 장애물 = 장애물 ± 0.02. gap_up = 0.96 - ymax, gap_down = ymin - 0.04.
기하 계획기 경유점은 팽창 장애물에서 0.005 더 바깥(DELTA).
expected_vertices는 계획기가 골라야 하는 꼭짓점 열 후보다(대칭이면 여러 개).
"""

S = "s"  # 현재 위치 자리표시
G = "g"  # 목표 자리표시

HANDMADE = [
    dict(
        id="H01", note="양쪽 우회 기본. 장애물이 정중앙",
        hand=(0.15, 0.50), goal=(0.85, 0.50), obs=(0.40, 0.30, 0.60, 0.70),
        # 팽창 [0.38, 0.28, 0.62, 0.72]. 직선 y=0.5가 가로지른다
        nominal_blocked=True, gap_up=0.26, gap_down=0.26, feasible=["up", "down"],
        plan_success=True, plan_sides={"up", "down"},
        expected_vertices=[
            [S, (0.375, 0.725), (0.625, 0.725), G],
            [S, (0.375, 0.275), (0.625, 0.275), G],
        ],
        n_demos={"up": 2, "down": 2},
    ),
    dict(
        id="H02", note="양쪽 우회. 위 간격이 생성 규칙의 최소값 0.02",
        hand=(0.10, 0.70), goal=(0.90, 0.70), obs=(0.42, 0.50, 0.58, 0.94),
        # 팽창 [0.40, 0.48, 0.60, 0.96]. 위 통로 0.96~0.98. 아래로 도는 편이 짧다
        nominal_blocked=True, gap_up=0.02, gap_down=0.46, feasible=["up", "down"],
        plan_success=True, plan_sides={"down"},
        expected_vertices=[[S, (0.395, 0.475), (0.605, 0.475), G]],
        n_demos={"up": 2, "down": 2},
    ),
    dict(
        id="H03", note="아래 간격 0.019. 생성 규칙(0.02 이상)에 못 미쳐 아래는 통로로 세지 않는다",
        hand=(0.10, 0.30), goal=(0.90, 0.30), obs=(0.42, 0.059, 0.58, 0.50),
        # 팽창 [0.40, 0.039, 0.60, 0.52]. 위로 도는 편이 짧다
        nominal_blocked=True, gap_up=0.46, gap_down=0.019, feasible=["up"],
        plan_success=True, plan_sides={"up"},
        expected_vertices=[[S, (0.395, 0.525), (0.605, 0.525), G]],
        n_demos={"up": 4},
    ),
    dict(
        id="H04", note="위쪽만 가능. 장애물 높이 최소 0.35, 바닥에 붙음",
        hand=(0.15, 0.25), goal=(0.85, 0.30), obs=(0.40, 0.00, 0.60, 0.35),
        # 팽창 [0.38, -0.02, 0.62, 0.37]. 아래는 닫힘(gap_down = -0.04)
        nominal_blocked=True, gap_up=0.61, gap_down=-0.04, feasible=["up"],
        plan_success=True, plan_sides={"up"},
        expected_vertices=[[S, (0.375, 0.375), (0.625, 0.375), G]],
        n_demos={"up": 4},
    ),
    dict(
        id="H05", note="위쪽만 가능. 장애물 높이 최대 0.94, 위 간격 0.02",
        hand=(0.15, 0.50), goal=(0.85, 0.50), obs=(0.40, 0.00, 0.60, 0.94),
        nominal_blocked=True, gap_up=0.02, gap_down=-0.04, feasible=["up"],
        plan_success=True, plan_sides={"up"},
        expected_vertices=[[S, (0.375, 0.965), (0.625, 0.965), G]],
        n_demos={"up": 4},
    ),
    dict(
        id="H06", note="아래쪽만 가능. H04를 y=0.5에 대해 뒤집은 장면",
        hand=(0.15, 0.75), goal=(0.85, 0.70), obs=(0.40, 0.65, 0.60, 1.00),
        nominal_blocked=True, gap_up=-0.04, gap_down=0.61, feasible=["down"],
        plan_success=True, plan_sides={"down"},
        expected_vertices=[[S, (0.375, 0.625), (0.625, 0.625), G]],
        n_demos={"down": 4},
    ),
    dict(
        id="H07", note="기존 경로가 그대로 유효. 재계획이 필요 없다",
        hand=(0.15, 0.30), goal=(0.85, 0.30), obs=(0.40, 0.60, 0.60, 0.80),
        # 팽창 [0.38, 0.58, 0.62, 0.82]. 직선 y=0.3은 닿지 않는다
        nominal_blocked=False, gap_up=0.16, gap_down=0.56, feasible=["up", "down"],
        plan_success=True, plan_sides={"down"},
        expected_vertices=[[S, G]],
        n_demos={"up": 2, "down": 2},
    ),
    dict(
        id="H08", note="불가능. 팽창 장애물이 위아래 경계를 모두 넘는다",
        hand=(0.15, 0.50), goal=(0.85, 0.50), obs=(0.40, 0.03, 0.60, 0.97),
        nominal_blocked=True, gap_up=-0.01, gap_down=-0.01, feasible=[],
        plan_success=False, plan_sides={"none"},
        expected_vertices=[],
        n_demos={},
    ),
    dict(
        id="H09", note="OOD 폭 0.34. 현재 위치와 목표가 장애물에 가장 가까운 x",
        hand=(0.22, 0.50), goal=(0.78, 0.50), obs=(0.28, 0.30, 0.62, 0.70),
        # 팽창 [0.26, 0.28, 0.64, 0.72]. 현재 위치 x=0.22는 팽창 왼쪽 변 0.26보다 왼쪽
        nominal_blocked=True, gap_up=0.26, gap_down=0.26, feasible=["up", "down"],
        plan_success=True, plan_sides={"up", "down"},
        expected_vertices=[
            [S, (0.255, 0.725), (0.645, 0.725), G],
            [S, (0.255, 0.275), (0.645, 0.275), G],
        ],
        n_demos={"up": 2, "down": 2},
    ),
    dict(
        id="H10", note="직선 경로가 팽창 장애물 윗변 위에 정확히 놓임. 접촉은 무효",
        hand=(0.15, 0.50), goal=(0.85, 0.50), obs=(0.40, 0.20, 0.60, 0.48),
        # 팽창 윗변 y = 0.50. 모서리 하나만 돌아도 통과한다
        nominal_blocked=True, gap_up=0.48, gap_down=0.16, feasible=["up", "down"],
        plan_success=True, plan_sides={"up"},
        expected_vertices=[
            [S, (0.375, 0.505), G],
            [S, (0.625, 0.505), G],
        ],
        n_demos={"up": 2, "down": 2},
    ),
    dict(
        id="H11", note="직선 경로가 윗변에서 2×TOL 위. 유효",
        hand=(0.15, 0.50 + 2e-7), goal=(0.85, 0.50 + 2e-7), obs=(0.40, 0.20, 0.60, 0.48),
        nominal_blocked=False, gap_up=0.48, gap_down=0.16, feasible=["up", "down"],
        plan_success=True, plan_sides={"up"},
        expected_vertices=[[S, G]],
        n_demos={"up": 2, "down": 2},
    ),
    dict(
        id="H12", note="직선 경로가 윗변에서 0.5×TOL 위. TOL 안쪽이라 접촉으로 본다",
        hand=(0.15, 0.50 + 5e-8), goal=(0.85, 0.50 + 5e-8), obs=(0.40, 0.20, 0.60, 0.48),
        nominal_blocked=True, gap_up=0.48, gap_down=0.16, feasible=["up", "down"],
        plan_success=True, plan_sides={"up"},
        expected_vertices=[
            [S, (0.375, 0.505), G],
            [S, (0.625, 0.505), G],
        ],
        n_demos={"up": 2, "down": 2},
    ),
]

# 선분·경로 단위 경계 사례. obs = (0.40, 0.30, 0.60, 0.70) → 팽창 [0.38, 0.28, 0.62, 0.72]
OBS_B = (0.40, 0.30, 0.60, 0.70)
T = 1e-7
BOUNDARY = [
    dict(id="B01", note="양 끝점은 안전하지만 선분이 장애물을 가로지름",
         path=[(0.30, 0.50), (0.70, 0.50)], valid=False),
    dict(id="B02", note="대각선이 팽창 왼위 모서리 (0.38, 0.72)를 정확히 지남",
         path=[(0.33, 0.67), (0.43, 0.77)], valid=False),
    dict(id="B03", note="B02를 위로 0.5×TOL 평행이동. TOL 안쪽이라 무효",
         path=[(0.33, 0.67 + 0.5 * T), (0.43, 0.77 + 0.5 * T)], valid=False),
    dict(id="B04", note="B02를 위로 4×TOL 평행이동. 모서리에서 충분히 떨어져 유효",
         path=[(0.33, 0.67 + 4 * T), (0.43, 0.77 + 4 * T)], valid=True),
    dict(id="B05", note="팽창 윗변 y=0.72 위에 겹쳐 놓인 선분",
         path=[(0.30, 0.72), (0.70, 0.72)], valid=False),
    dict(id="B06", note="윗변에서 2×TOL 위를 지나는 수평 선분",
         path=[(0.30, 0.72 + 2 * T), (0.70, 0.72 + 2 * T)], valid=True),
    dict(id="B07", note="팽창 장애물 안에 통째로 들어간 선분",
         path=[(0.45, 0.45), (0.55, 0.55)], valid=False),
    dict(id="B08", note="끝점이 축소 테이블 경계 y=0.98 위. 접촉은 무효",
         path=[(0.30, 0.90), (0.30, 0.98)], valid=False),
    dict(id="B09", note="끝점이 축소 테이블 경계에서 2×TOL 안쪽",
         path=[(0.30, 0.90), (0.30, 0.98 - 2 * T)], valid=True),
    dict(id="B10", note="끝점이 테이블 밖(y=1.01)",
         path=[(0.30, 0.90), (0.30, 1.01)], valid=False),
    dict(id="B11", note="NaN 좌표",
         path=[(0.30, 0.90), (float("nan"), 0.90)], valid=False),
    dict(id="B12", note="Inf 좌표",
         path=[(0.30, 0.90), (float("inf"), 0.90)], valid=False),
    dict(id="B13", note="길이 0 선분(같은 점 반복), 장애물 밖",
         path=[(0.30, 0.90), (0.30, 0.90)], valid=True),
    dict(id="B14", note="길이 0 선분이 팽창 장애물 변 위",
         path=[(0.38, 0.50), (0.38, 0.50)], valid=False),
    dict(id="B15", note="수직 선분이 팽창 왼쪽 변에서 2×TOL 왼쪽",
         path=[(0.38 - 2 * T, 0.10), (0.38 - 2 * T, 0.90)], valid=True),
    dict(id="B16", note="수직 선분이 팽창 왼쪽 변에서 0.5×TOL 왼쪽",
         path=[(0.38 - 0.5 * T, 0.10), (0.38 - 0.5 * T, 0.90)], valid=False),
]
