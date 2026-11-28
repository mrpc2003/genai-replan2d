"""E3·E4 공통 모듈(scripts/timed_eval.py)의 판정·집계·재표집 규칙 검사."""
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import timed_eval as te  # noqa: E402
from replan2d.data import load_split  # noqa: E402


def rec(ms, valid, nonfinite=False, **kw):
    r = dict(total_ms=ms, valid=valid, nonfinite_any=nonfinite)
    r.update(kw)
    return r


def test_grid_has_twelve_budget_configs():
    assert len(te.GRID) == 12 and len({te.cfg_id(c) for c in te.GRID}) == 12
    assert set(te.REFERENCE) <= {te.cfg_id(c) for c in te.GRID}
    for c in te.GRID + te.BASELINES:
        assert te.cfg_from_id(te.cfg_id(c)) == c


def test_outcome_timeout_first_then_success_numerical_novalid():
    assert te.outcome(rec(5.01, True), 5.0) == "timeout"         # 유효해도 예산을 넘으면 실패
    assert te.outcome(rec(5.0, True), 5.0) == "success"          # 경계값은 예산 이내
    assert te.outcome(rec(1.0, False, True), 5.0) == "numerical"
    assert te.outcome(rec(1.0, False), 5.0) == "no_valid"


def test_scene_score_averages_repeats_then_seeds():
    idx = {11: {"a": [rec(1, True), rec(1, False)], "b": [rec(1, True)]},
           29: {"a": [rec(1, True), rec(1, True)], "b": [rec(1, False)]}}
    scene, seed_means = te.scene_scores(idx, ["a", "b"], lambda r: float(r["valid"]))
    np.testing.assert_allclose(scene, [0.75, 0.5])
    assert seed_means == {11: 0.75, 29: 0.5}      # s29: a=(1+1)/2, b=0 → 0.5


def test_select_per_budget_uses_budget_and_latency_tiebreak():
    ids = ["a", "b"]
    fast = {11: {"a": [rec(3, True)], "b": [rec(3, False)]}}
    slow = {11: {"a": [rec(30, True)], "b": [rec(30, True)]}}
    tie = {11: {"a": [rec(2, True)], "b": [rec(2, False)]}}
    out = te.select_per_budget({"fast": fast, "slow": slow, "tie": tie}, ids, ["fast", "slow", "tie"])
    assert out["5"]["cfg"] == "tie"          # fast와 성공률 0.5 동률, 평균 지연이 더 짧다
    assert out["100"]["cfg"] == "slow"       # 예산이 넉넉하면 성공률 1.0인 느린 구성
    assert out["20"]["cfg"] == "tie"


def test_bootstrap_resamples_whole_clusters_within_strata():
    meta = [dict(parent=p, scene_type=t) for p, t in
            [("p0", "both"), ("p0", "up_only"), ("p1", "both"), ("p1", "down_only"), ("p2", "both"), ("p3", "both")]]
    W = te.bootstrap_weights(meta, n_boot=300, seed=1)
    assert W.shape == (300, 6)
    np.testing.assert_array_equal(W[:, 0], W[:, 1])            # 같은 군집은 함께 뽑힌다
    np.testing.assert_array_equal(W[:, 2], W[:, 3])
    np.testing.assert_array_equal(W[:, 0], np.ones(300))   # 층 (both, up_only)·(both, down_only)는 군집이 1개씩이라
    np.testing.assert_array_equal(W[:, 2], np.ones(300))   # 항상 한 번씩 뽑힌다
    np.testing.assert_array_equal(W[:, 4] + W[:, 5], 2 * np.ones(300))   # 층 (both,)에 군집 2개
    assert te.boot_ci(W, np.ones(6)) == (1.0, 1.0, 1.0)
    p, lo, hi = te.boot_ci(W, np.array([1, 1, 0, 0, 1, 0.0]))
    assert lo <= p <= hi


def test_bootstrap_is_paired_across_methods():
    meta = [dict(parent=f"p{i}", scene_type="both") for i in range(20)]
    W = te.bootstrap_weights(meta, n_boot=500, seed=3)
    a = np.linspace(0, 1, 20)
    _, lo, hi = te.boot_ci(W, a - a)
    assert lo == hi == 0.0                    # 같은 재표집이면 동일 방법의 차이는 0


@pytest.fixture(scope="module")
def pilot_scenes():
    return load_split(ROOT / "data" / "pilot_val")[0][:6]


def test_nominal_valid_scene_skips_model(pilot_scenes):
    sc = te.unperturbed(pilot_scenes[0])
    for cfg in te.GRID[:1] + te.BASELINES:
        r, path = te.plan_call(cfg, sc, None, None, eval_seed=0, repeat=0, device="cpu")
        assert r["called"] is False and r["valid"] and r["gen_ms"] == 0.0
        np.testing.assert_allclose(path, np.asarray(sc.nominal_path))


def test_planner_call_matches_checker(pilot_scenes):
    for sc in pilot_scenes:
        r, path = te.plan_call(dict(kind="planner", sampler=None, S=None, K=1), sc, None, None,
                               eval_seed=0, repeat=0, device="cpu")
        assert r["called"] and r["total_ms"] >= r["gen_ms"] > 0
        assert r["valid"] == (path is not None)


def test_run_timed_writes_one_record_per_call(tmp_path, pilot_scenes):
    out = tmp_path / "r.jsonl.gz"
    n = te.run_timed([dict(kind="planner", sampler=None, S=None, K=1)], pilot_scenes, {11: {}, 29: {}}, None,
                     repeats=2, eval_seed=0, device="cpu", out_path=out, log=lambda *a, **k: None)
    recs = te.read_records(out)
    assert n == len(recs) == 2 * len(pilot_scenes)            # 계획기는 학습 시드 없이 seed=0 한 번
    assert {r["seed"] for r in recs} == {0}
    assert sorted({r["repeat"] for r in recs}) == [0, 1]


def test_e4_refuses_wrong_plan_hash(tmp_path):
    plan = tmp_path / "frozen_plan.json"
    plan.write_text(json.dumps({"x": 1}))
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "e4_test.py"), "--stage", "report", "--data", "x",
                        "--plan", str(plan), "--plan-sha", "0" * 64, "--out", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "해시 불일치" in p.stderr
