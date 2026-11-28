"""E0 독립 검증. 구현(replan2d)과 따로 쓴 기준 검사기·수작업 기대값으로 대조한다."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import exact_ref as X  # noqa: E402
from handmade_scenes import BOUNDARY, HANDMADE, OBS_B  # noqa: E402

from replan2d import demos as D  # noqa: E402
from replan2d import geometry as G  # noqa: E402
from replan2d import planner as P  # noqa: E402
from replan2d import scene as S  # noqa: E402
from replan2d.config import DELTA, H, MIN_GAP, R, TOL  # noqa: E402


def _scene(h):
    return S.make_scene(np.array(h["hand"]), np.array(h["goal"]), np.array(h["obs"]),
                        scene_id=h["id"], split="handmade", scene_type="handmade")


def _expand(verts, h):
    out = []
    for v in verts:
        out.append(h["hand"] if v == "s" else h["goal"] if v == "g" else v)
    return [tuple(map(float, v)) for v in out]


def test_constants_match_plan():
    assert (R, TOL, H, DELTA, MIN_GAP) == (0.02, 1e-7, 16, 0.005, 0.02)


@pytest.mark.parametrize("b", BOUNDARY, ids=[b["id"] for b in BOUNDARY])
def test_boundary_cases(b):
    path = np.array(b["path"], dtype=float)
    assert G.check_path(path, OBS_B, n_points=None).valid is b["valid"], b["note"]
    assert G.path_valid(path, OBS_B, n_points=None) is b["valid"]
    assert X.path_valid_exact(b["path"], OBS_B) is b["valid"], "기준 검사기와 기대값 불일치"


@pytest.mark.parametrize("h", HANDMADE, ids=[h["id"] for h in HANDMADE])
def test_handmade_scene(h):
    sc = _scene(h)
    hand, goal, obs = np.array(h["hand"]), np.array(h["goal"]), np.array(h["obs"])
    nominal = np.array(sc.nominal_path)

    # 직선 경로: 16점, 끝점 보존, 막힘 판정
    assert nominal.shape == (H, 2)
    assert np.array_equal(nominal[0], hand) and np.array_equal(nominal[-1], goal)
    assert sc.nominal_blocked is h["nominal_blocked"]
    assert (not X.path_valid_exact(nominal, obs)) is h["nominal_blocked"]

    # 통로 간격과 가능한 쪽
    gap_up, gap_down = G.corridor_gaps(obs)
    assert gap_up == pytest.approx(h["gap_up"], abs=1e-9)
    assert gap_down == pytest.approx(h["gap_down"], abs=1e-9)
    assert sc.feasible_sides == h["feasible"]

    # 기하 계획기
    res = P.plan_geometric(hand, goal, obs)
    assert res.success is h["plan_success"]
    best_len, best_verts = X.brute_force_shortest(hand, goal, obs)
    if not h["plan_success"]:
        assert res.path_16 is None and best_verts is None and res.side == "none"
    else:
        assert res.side in h["plan_sides"]
        expected = [_expand(v, h) for v in h["expected_vertices"]]
        got = [tuple(map(float, v)) for v in np.asarray(res.vertices)]
        assert any(len(got) == len(e) and np.allclose(got, e, atol=1e-9) for e in expected), got
        assert res.length == pytest.approx(X.polyline_length(expected[0]), abs=1e-9)
        assert res.length == pytest.approx(best_len, abs=1e-9)
        p16 = np.asarray(res.path_16)
        assert p16.shape == (H, 2)
        assert np.array_equal(p16[0], hand) and np.array_equal(p16[-1], goal)
        assert X.path_valid_exact(p16, obs)
        assert X.side_ref(p16, obs) == res.side

    # 시범
    demos = D.make_demos(sc)
    counts = {}
    for d in demos:
        counts[d.route_side] = counts.get(d.route_side, 0) + 1
        p = np.array(d.path_16)
        assert p.shape == (H, 2)
        assert np.array_equal(p[0], hand) and np.array_equal(p[-1], goal)
        assert X.path_valid_exact(p, obs), (h["id"], d.path_id)
        assert X.side_ref(p, obs) == d.route_side
        lo, hi = D.margin_range(obs, d.route_side)
        assert lo - 1e-15 <= d.teacher_margin <= hi + 1e-15
        assert d.length == pytest.approx(X.polyline_length([tuple(q) for q in p]), abs=1e-9)
        assert d.min_clearance > TOL
        if res.success:
            assert d.length >= res.length - 1e-9
    assert counts == h["n_demos"]
    assert [d.path_id for d in demos] == list(range(len(demos)))


def test_h06_is_mirror_of_h04():
    h04 = next(h for h in HANDMADE if h["id"] == "H04")
    h06 = next(h for h in HANDMADE if h["id"] == "H06")
    m = S.mirror_scene(_scene(h04), scene_id="H04m")
    assert np.allclose(m.hand_xy, h06["hand"], atol=1e-12)
    assert np.allclose(m.goal_xy, h06["goal"], atol=1e-12)
    assert np.allclose(m.obstacle_after, h06["obs"], atol=1e-12)
    assert m.feasible_sides == ["down"] and m.scene_type == "down_only"


def test_float_checker_agrees_with_exact_on_random_segments():
    rng = np.random.default_rng(20261121)
    n_hit = 0
    for i in range(12000):
        x0, y0 = rng.uniform(0.1, 0.6, size=2)
        rect = np.array([x0, y0, x0 + rng.uniform(0.05, 0.3), y0 + rng.uniform(0.05, 0.3)])
        if i % 3 == 0:
            p, q = rng.uniform(-0.1, 1.1, size=2), rng.uniform(-0.1, 1.1, size=2)
        else:
            # 경계 근처: 변이나 모서리에서 0.5×TOL 또는 2×TOL 떨어진 점을 지나게 한다
            k = rng.choice([0.5, 2.0]) * TOL * rng.choice([-1.0, 1.0])
            cx = rng.choice([rect[0], rect[2]]) if i % 3 == 1 else rng.uniform(rect[0], rect[2])
            cy = rng.choice([rect[1], rect[3]])
            ang = rng.uniform(0, math.pi)
            d = np.array([math.cos(ang), math.sin(ang)]) * rng.uniform(0.05, 0.4)
            c = np.array([cx, cy + k])
            p, q = c - d, c + d * rng.uniform(0.0, 1.0)
        a = G.segment_hits_rect(p, q, rect)
        b = X.seg_hits_rect_exact(p, q, tuple(X.F(float(v)) for v in rect))
        assert a is b or bool(a) == b, (i, p, q, rect)
        n_hit += int(b)
    assert 1000 < n_hit < 11000  # 두 판정이 모두 충분히 나왔는지


@pytest.mark.parametrize("scene_type", ["both", "up_only"])
@pytest.mark.parametrize("regime", ["id", "ood"])
def test_random_scenes_against_reference(scene_type, regime):
    wlo, whi = (0.12, 0.22) if regime == "id" else (0.26, 0.34)
    for seed in range(150):
        sc = S.generate_scene(seed, scene_type, regime, scene_id=f"t{seed}", split="test")
        scenes = [sc]
        if scene_type == "up_only":
            scenes.append(S.mirror_scene(sc, scene_id=f"t{seed}m"))
        base_demos = None
        for k, s in enumerate(scenes):
            hand, goal, obs = np.array(s.hand_xy), np.array(s.goal_xy), np.array(s.obstacle_after)
            # 표 1 범위와 수락 조건
            assert 0.08 <= hand[0] <= 0.22 and 0.78 <= goal[0] <= 0.92
            assert 0.20 - 1e-12 <= hand[1] <= 0.80 + 1e-12 and 0.20 - 1e-12 <= goal[1] <= 0.80 + 1e-12
            assert wlo - 1e-12 <= obs[2] - obs[0] <= whi + 1e-12
            assert 0.45 - 1e-12 <= (obs[0] + obs[2]) / 2 <= 0.55 + 1e-12
            assert s.nominal_blocked and not X.path_valid_exact(s.nominal_path, obs)
            want = ["up", "down"] if scene_type == "both" else (["up"] if k == 0 else ["down"])
            assert s.feasible_sides == want
            gaps = dict(zip(["up", "down"], G.corridor_gaps(obs)))
            assert s.min_corridor_gap == pytest.approx(min(gaps[x] for x in want), abs=1e-12)
            assert s.min_corridor_gap >= MIN_GAP - TOL
            assert all(o > 1.0 for o in (s.obstacle_before[1], s.obstacle_before[3]))

            # 계획기 = 전수 탐색 최단
            res = P.plan_geometric(hand, goal, obs)
            best_len, _ = X.brute_force_shortest(hand, goal, obs)
            assert res.success and res.length == pytest.approx(best_len, abs=1e-9)
            assert X.path_valid_exact(res.path_16, obs)

            # 시범 4개: 유효, 쪽 배분, 계획기보다 짧지 않음
            demos = D.make_demos(s)
            assert len(demos) == 4
            sides = [d.route_side for d in demos]
            assert sides == (["up", "up", "down", "down"] if scene_type == "both" else want * 4)
            for d in demos:
                p = np.array(d.path_16)
                assert X.path_valid_exact(p, obs) and X.side_ref(p, obs) == d.route_side
                assert np.array_equal(p[0], hand) and np.array_equal(p[-1], goal)
                assert d.length >= res.length - 1e-9
            if k == 0:
                base_demos, base_len = demos, res.length
            else:  # 대칭 장면: 같은 margin, 뒤집힌 경로, 같은 길이
                assert res.length == pytest.approx(base_len, abs=1e-9)
                for d0, d1 in zip(base_demos, demos):
                    assert d1.teacher_margin == pytest.approx(d0.teacher_margin, abs=1e-12)
                    p0, p1 = np.array(d0.path_16), np.array(d1.path_16)
                    assert np.allclose(p1[:, 0], p0[:, 0], atol=1e-9)
                    assert np.allclose(p1[:, 1], 1.0 - p0[:, 1], atol=1e-9)


def test_resample_properties_on_random_polylines():
    rng = np.random.default_rng(7)
    for _ in range(500):
        nv = int(rng.integers(2, 9))
        verts = rng.uniform(0.05, 0.95, size=(nv, 2))
        out = D.resample_polyline(verts)
        assert out.shape == (H, 2)
        # 꼭짓점이 순서대로 비트 단위 보존
        idx, j = [], 0
        for v in verts:
            while not np.array_equal(out[j], v):
                j += 1
            idx.append(j)
            j += 1
        assert idx[0] == 0 and idx[-1] == H - 1
        vl = [tuple(v) for v in verts]
        assert max(X.dist_point_to_polyline(tuple(p), vl) for p in out) < 1e-12
        # 최대 잔여법: 선분별 추가 점 수가 비례 몫에서 1 미만으로 벗어남
        seg = np.linalg.norm(np.diff(verts, axis=0), axis=1)
        quota = (H - nv) * seg / seg.sum()
        extra = np.diff(idx) - 1
        assert extra.sum() == H - nv and np.all(np.abs(extra - quota) < 1.0 + 1e-9)
        # 선분 안에서는 등간격
        for a, b in zip(idx[:-1], idx[1:]):
            d = np.linalg.norm(np.diff(out[a:b + 1], axis=0), axis=1)
            assert np.allclose(d, d.mean(), atol=1e-12)
