"""E1 독립 검증. 확산 수식을 numpy로 따로 구현해 replan2d.diffusion과 원소 단위로 대조한다."""
from __future__ import annotations

import math
import os
import sys
import zlib

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from replan2d import data as DT  # noqa: E402
from replan2d import diffusion as DF  # noqa: E402
from replan2d import evaluate as EV  # noqa: E402
from replan2d import models as M  # noqa: E402
from replan2d import train as TR  # noqa: E402
from replan2d.demos import make_demos  # noqa: E402
from replan2d.scene import make_scene  # noqa: E402

T = 64


def SUMMARY_ALL(s):
    """summarize 결과에서 전체 요약 부분을 꺼낸다(키 이름은 구현을 따른다)."""
    for key in ("all", "overall", "total"):
        if key in s:
            return s[key]
    return s


# ---------- 기준 구현 (numpy float64, 계획서 5.1절과 DDPM·DDIM 원 논문 식) ----------

def ref_schedule(T=64, s=0.008, max_beta=0.999):
    def f(u):
        return math.cos(((u / T) + s) / (1 + s) * math.pi / 2) ** 2
    betas = np.array([min(1 - f(t) / f(t - 1), max_beta) for t in range(1, T + 1)])
    alphas = 1.0 - betas
    return betas, alphas, np.cumprod(alphas)


def ref_ddpm(eps_fn, cond, z, step_noise, start=None):
    betas, alphas, ab = ref_schedule()
    start = T - 1 if start is None else start
    for i in range(start, -1, -1):
        e = eps_fn(z, i, cond)
        mean = (z - betas[i] / np.sqrt(1 - ab[i]) * e) / np.sqrt(alphas[i])
        if i > 0:
            var = betas[i] * (1 - ab[i - 1]) / (1 - ab[i])
            z = mean + np.sqrt(var) * step_noise[i]
        else:
            z = mean
    return z


def ref_ddim(eps_fn, cond, z, S):
    _, _, ab = ref_schedule()
    stride = T // S
    ts = [stride * k for k in range(S - 1, -1, -1)]
    for j, i in enumerate(ts):
        e = eps_fn(z, i, cond)
        z0 = (z - np.sqrt(1 - ab[i]) * e) / np.sqrt(ab[i])
        if j == S - 1:
            z = z0
        else:
            p = ts[j + 1]
            z = np.sqrt(ab[p]) * z0 + np.sqrt(1 - ab[p]) * e
    return z


class ToyEps(torch.nn.Module):
    """학습 없이 쓰는 고정 함수. numpy와 torch 양쪽에서 같은 값을 낸다."""

    def __init__(self, seed=3):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.A = rng.normal(size=(28, 28)) * 0.15
        self.B = rng.normal(size=(8, 28)) * 0.3

    def np_call(self, z, i, cond):
        return np.tanh(z @ self.A + cond @ self.B + 0.01 * i)

    def forward(self, z_t, t_idx, cond):
        A = torch.as_tensor(self.A, dtype=z_t.dtype)
        B = torch.as_tensor(self.B, dtype=z_t.dtype)
        return torch.tanh(z_t @ A + cond @ B + 0.01 * t_idx.to(z_t.dtype)[:, None])


@pytest.fixture(scope="module")
def sched():
    return DF.cosine_schedule()


def _toy_inputs(B=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(B, 8)), rng.normal(size=(B, 28)), rng.normal(size=(T, B, 28))


# ---------- 스케줄과 forward 과정 ----------

def test_schedule_matches_reference(sched):
    betas, alphas, ab = ref_schedule()
    assert sched.T == T
    assert np.allclose(sched.betas.numpy(), betas, atol=1e-14)
    assert np.allclose(sched.alphas.numpy(), alphas, atol=1e-14)
    assert np.allclose(sched.alpha_bars.numpy(), ab, rtol=1e-12, atol=0)
    assert betas[-1] == 0.999 and np.all(np.diff(ab) < 0)
    # 손 계산: ᾱ_63 = cos²((63/64 + 0.008)/1.008 · π/2) / cos²(0.008/1.008 · π/2) ≈ 5.93e-4
    assert ab[62] == pytest.approx(5.93e-4, rel=5e-3)
    assert ab[63] == pytest.approx(ab[62] * 1e-3, rel=1e-9)


def test_q_sample_and_predict_z0(sched):
    _, _, ab = ref_schedule()
    rng = np.random.default_rng(1)
    z0, eps = rng.normal(size=(64, 28)), rng.normal(size=(64, 28))
    t_idx = np.arange(64)
    want = np.sqrt(ab[t_idx])[:, None] * z0 + np.sqrt(1 - ab[t_idx])[:, None] * eps
    got = DF.q_sample(torch.tensor(z0), torch.tensor(t_idx), torch.tensor(eps), sched)
    assert np.allclose(got.numpy(), want, atol=1e-12)
    back = DF.predict_z0(got, torch.tensor(t_idx), torch.tensor(eps), sched)
    # t = 64는 sqrt(ᾱ) ≈ 7.7e-4로 나누므로 오차가 커진다. 상대 오차로 본다
    assert np.allclose(back.numpy()[:60], z0[:60], atol=1e-9)
    assert np.allclose(back.numpy(), z0, atol=1e-6)


def test_q_sample_statistics(sched):
    _, _, ab = ref_schedule()
    g = torch.Generator().manual_seed(0)
    z0 = torch.full((200_000, 1), 0.4, dtype=torch.float64)
    for i in (0, 20, 45, 63):
        eps = torch.randn(z0.shape, generator=g, dtype=torch.float64)
        zt = DF.q_sample(z0, torch.full((len(z0),), i), eps, sched)
        assert zt.mean().item() == pytest.approx(math.sqrt(ab[i]) * 0.4, abs=0.01)
        assert zt.var().item() == pytest.approx(1 - ab[i], rel=0.02)


def test_noise_loss_matches_manual(sched):
    torch.manual_seed(0)
    model = M.NoisePredictor()
    z0, cond, eps = torch.randn(32, 28), torch.randn(32, 8), torch.randn(32, 28)
    t_idx = torch.randint(0, T, (32,))
    zt = DF.q_sample(z0, t_idx, eps, sched)
    want = ((eps - model(zt, t_idx, cond)) ** 2).mean()
    got = DF.noise_loss(model, z0, cond, t_idx, eps, sched)
    assert got.item() == pytest.approx(want.item(), rel=1e-6)


# ---------- 역확산: 원소 단위 대조 ----------

def test_ddpm_sampler_matches_reference(sched):
    toy = ToyEps()
    cond, z, noise = _toy_inputs()
    want = ref_ddpm(toy.np_call, cond, z.copy(), noise)
    got = DF.sample_ddpm(toy, torch.tensor(cond), torch.tensor(z), torch.tensor(noise), sched)
    assert np.allclose(got.numpy(), want, rtol=1e-9, atol=1e-9)
    # 중간 단계에서 시작(노이즈를 넣은 시범을 복원할 때 쓰는 경로)
    want = ref_ddpm(toy.np_call, cond, z.copy(), noise, start=31)
    got = DF.sample_ddpm(toy, torch.tensor(cond), torch.tensor(z), torch.tensor(noise), sched, start_idx=31)
    assert np.allclose(got.numpy(), want, rtol=1e-9, atol=1e-9)


def test_ddpm_last_step_adds_no_noise(sched):
    toy = ToyEps()
    cond, z, noise = _toy_inputs()
    noise2 = noise.copy()
    noise2[0] += 100.0  # t_idx = 0 단계의 noise는 쓰이지 않아야 한다
    a = DF.sample_ddpm(toy, torch.tensor(cond), torch.tensor(z), torch.tensor(noise), sched)
    b = DF.sample_ddpm(toy, torch.tensor(cond), torch.tensor(z), torch.tensor(noise2), sched)
    assert torch.equal(a, b)


@pytest.mark.parametrize("S", [8, 16, 32, 64])
def test_ddim_sampler_matches_reference(sched, S):
    toy = ToyEps()
    cond, z, _ = _toy_inputs()
    want = ref_ddim(toy.np_call, cond, z.copy(), S)
    got = DF.sample_ddim(toy, torch.tensor(cond), torch.tensor(z), sched, S)
    assert np.allclose(got.numpy(), want, rtol=1e-9, atol=1e-9)
    stride = T // S
    assert DF.ddim_timesteps(T, S) == [stride * k for k in range(S - 1, -1, -1)]


def test_trajectory_records_every_step(sched):
    toy = ToyEps()
    cond, z, noise = _toy_inputs()
    z0, traj = DF.sample_ddpm(toy, torch.tensor(cond), torch.tensor(z), torch.tensor(noise), sched,
                              return_trajectory=True)
    assert [s["t_idx"] for s in traj] == list(range(T - 1, -1, -1))
    assert torch.allclose(traj[0]["z_t"], torch.tensor(z))
    _, _, ab = ref_schedule()
    s = traj[10]
    e = toy.np_call(s["z_t"].numpy(), s["t_idx"], cond)
    want = (s["z_t"].numpy() - np.sqrt(1 - ab[s["t_idx"]]) * e) / np.sqrt(ab[s["t_idx"]])
    assert np.allclose(s["z0_hat"].numpy(), want, rtol=1e-9, atol=1e-9)
    _, traj = DF.sample_ddim(toy, torch.tensor(cond), torch.tensor(z), sched, 8, return_trajectory=True)
    assert [s["t_idx"] for s in traj] == [56, 48, 40, 32, 24, 16, 8, 0]


# ---------- 역확산: 정답을 아는 분포로 통계 확인 ----------

class GaussianOracle(torch.nn.Module):
    """데이터가 N(mu, sigma² I)일 때의 최적 노이즈 예측기(닫힌 식)."""

    def __init__(self, mu, sigma):
        super().__init__()
        self.mu, self.sigma = mu, sigma
        self.ab = torch.tensor(ref_schedule()[2])

    def forward(self, z_t, t_idx, cond):
        ab = self.ab[t_idx].to(z_t.dtype)[:, None]
        v = ab * self.sigma ** 2 + 1 - ab
        return torch.sqrt(1 - ab) * (z_t - torch.sqrt(ab) * self.mu) / v


def _expected_std_ddpm(sigma):
    betas, alphas, ab = ref_schedule()
    var = 1.0
    for i in range(T - 1, -1, -1):
        v = ab[i] * sigma ** 2 + 1 - ab[i]
        a = (1 - betas[i] / v) / math.sqrt(alphas[i])
        post = betas[i] * (1 - ab[i - 1]) / (1 - ab[i]) if i > 0 else 0.0
        var = a * a * var + post
    return math.sqrt(var)


def _expected_ddim(mu, sigma, S):
    """z_start ~ N(0, I)에서 시작했을 때 DDIM 출력의 (평균, 표준편차). 선형 점화식이라 정확하다."""
    _, _, ab = ref_schedule()
    stride = T // S
    ts = [stride * k for k in range(S - 1, -1, -1)]
    off, var = -math.sqrt(ab[ts[0]]) * mu, 1.0   # u = z - sqrt(ᾱ)·mu 의 평균과 분산
    for j, i in enumerate(ts):
        v = ab[i] * sigma ** 2 + 1 - ab[i]
        abp = 1.0 if j == S - 1 else ab[ts[j + 1]]
        coef = (math.sqrt(abp * ab[i]) * sigma ** 2 + math.sqrt((1 - abp) * (1 - ab[i]))) / v
        off, var = coef * off, coef * coef * var
    return mu + off, math.sqrt(var)


def test_samplers_recover_known_gaussian(sched):
    mu, sigma, B = 0.3, 0.5, 40_000
    oracle = GaussianOracle(mu, sigma)
    g = torch.Generator().manual_seed(0)
    cond = torch.zeros(B, 8, dtype=torch.float64)
    z = torch.randn(B, 28, generator=g, dtype=torch.float64)
    noise = torch.randn(T, B, 28, generator=g, dtype=torch.float64)

    out = DF.sample_ddpm(oracle, cond, z, noise, sched)
    assert out.mean().item() == pytest.approx(mu, abs=0.01)
    assert out.std().item() == pytest.approx(_expected_std_ddpm(sigma), rel=0.01)
    assert _expected_std_ddpm(sigma) == pytest.approx(sigma, rel=0.3)  # 방법 자체의 근사 오차

    for S in (8, 16, 32):
        out = DF.sample_ddim(oracle, cond, z, sched, S)
        want_mean, want_std = _expected_ddim(mu, sigma, S)
        assert out.mean().item() == pytest.approx(want_mean, abs=0.005)
        assert out.std().item() == pytest.approx(want_std, rel=0.01)
        assert want_std == pytest.approx(sigma, rel=0.3)


# ---------- 모델 ----------

def test_time_embedding_formula():
    t = torch.tensor([0, 1, 17, 63])
    got = M.sinusoidal_embedding(t, 32).double().numpy()
    freqs = np.exp(-math.log(10000.0) * np.arange(16) / 16)
    args = t.numpy()[:, None] * freqs[None]
    assert np.allclose(got, np.concatenate([np.sin(args), np.cos(args)], axis=1), atol=1e-6)


def test_model_shapes_and_sizes():
    shapes = lambda m: [(l.in_features, l.out_features) for l in m.modules() if isinstance(l, torch.nn.Linear)]
    assert shapes(M.NoisePredictor()) == [(68, 256), (256, 256), (256, 256), (256, 28)]
    assert shapes(M.SingleMLP()) == [(8, 256), (256, 256), (256, 256), (256, 28)]
    assert sorted(shapes(M.TwoHeadMLP())) == sorted([(8, 256), (256, 256), (256, 256), (256, 28), (256, 28)])
    assert M.count_parameters(M.NoisePredictor()) == 156_444
    assert M.count_parameters(M.SingleMLP()) == 141_084
    assert M.count_parameters(M.TwoHeadMLP()) == 148_280
    assert isinstance(M.build_model("ddpm"), M.NoisePredictor)
    assert isinstance(M.build_model("single"), M.SingleMLP)
    assert isinstance(M.build_model("twohead"), M.TwoHeadMLP)
    assert M.NoisePredictor()(torch.zeros(4, 28), torch.zeros(4, dtype=torch.long), torch.zeros(4, 8)).shape == (4, 28)
    assert M.TwoHeadMLP()(torch.zeros(4, 8)).shape == (4, 2, 28)


def test_twohead_loss_uses_only_the_labelled_head():
    class Fixed(torch.nn.Module):
        def forward(self, cond):
            out = torch.zeros(len(cond), 2, 28)
            out[:, 0] = 1.0   # up 머리
            out[:, 1] = -1.0  # down 머리
            return out
    cond = torch.zeros(4, 8)
    z = torch.cat([torch.ones(2, 28), -torch.ones(2, 28)])
    assert TR.compute_loss("twohead", Fixed(), cond, z, torch.tensor([0, 0, 1, 1])).item() == pytest.approx(0.0)
    assert TR.compute_loss("twohead", Fixed(), cond, z, torch.tensor([1, 1, 0, 0])).item() == pytest.approx(4.0)


# ---------- 데이터 ----------

def _scene(seed_id="s0", hand=(0.15, 0.5), goal=(0.85, 0.45), obs=(0.40, 0.30, 0.60, 0.70), seed=5):
    return make_scene(np.array(hand), np.array(goal), np.array(obs), scene_id=seed_id, split="t",
                      scene_type="both", scene_seed=seed)


def test_normalisation_roundtrip_and_condition():
    sc = _scene()
    demos = make_demos(sc)
    cond = DT.scene_condition(sc)
    assert np.allclose(cond, 2 * np.array([0.15, 0.5, 0.85, 0.45, 0.40, 0.30, 0.60, 0.70]) - 1, atol=1e-15)
    for d in demos:
        p = np.array(d.path_16)
        z = DT.path_to_z(p)
        assert z.shape == (28,)
        assert np.allclose(z, (2 * p[1:15] - 1).reshape(-1), atol=1e-15)   # [x1, y1, x2, y2, ...]
        back = DT.z_to_path(z, sc.hand_xy, sc.goal_xy)
        assert np.allclose(back, p, atol=1e-12)
        assert np.array_equal(back[0], p[0]) and np.array_equal(back[-1], p[-1])
    # 범위를 벗어난 값도 자르지 않는다
    wild = DT.z_to_path(np.full(28, 3.0), sc.hand_xy, sc.goal_xy)
    assert np.allclose(wild[1:15], 2.0)


def test_demoset_batches_follow_scene_then_demo_sampling():
    scenes = [_scene(f"s{i}", hand=(0.10 + 0.02 * i, 0.5), seed=i) for i in range(5)]
    demos = [d for s in scenes for d in make_demos(s)]
    ds = DT.DemoSet(scenes, demos)
    assert ds.cond.shape == (5, 8) and ds.z.shape == (5, 4, 28) and ds.side.shape == (5, 4)
    assert ds.side[0].tolist() == [0, 0, 1, 1]
    cond, z, side = ds.sample_batch(20_000, torch.Generator().manual_seed(0))
    assert cond.shape == (20_000, 8) and z.shape == (20_000, 28) and side.shape == (20_000,)
    # 뽑힌 (cond, z, side)가 실제 장면·시범 쌍인지, 장면과 시범이 균등한지
    counts = np.zeros((5, 4))
    for i in range(5):
        hit = (cond == ds.cond[i]).all(dim=1)
        for j in range(4):
            m = hit & (z == ds.z[i, j]).all(dim=1)
            assert (side[m] == ds.side[i, j]).all()
            counts[i, j] = m.sum().item()
    assert counts.sum() == 20_000
    assert np.all(np.abs(counts / 20_000 - 0.05) < 0.01)
    c2, z2, s2 = ds.all_pairs()
    assert c2.shape == (20, 8) and z2.shape == (20, 28) and s2.shape == (20,)
    sub = ds.subset([1, 3])
    assert sub.cond.shape == (2, 8) and torch.equal(sub.z[1], ds.z[3])


# ---------- 후보 생성과 판정 ----------

def test_candidate_noise_is_reproducible_and_independent():
    z, n = EV.candidate_noise(7, "pilot-both-0003", 2, 1)
    rng = np.random.default_rng([7, zlib.crc32(b"pilot-both-0003"), 2, 1])
    wz = rng.standard_normal(28)
    wn = rng.standard_normal((T, 28))
    assert z.dtype == np.float32 and n.dtype == np.float32
    assert np.array_equal(z, wz.astype(np.float32)) and np.array_equal(n, wn.astype(np.float32))
    z2, _ = EV.candidate_noise(7, "pilot-both-0003", 2, 2)
    z3, _ = EV.candidate_noise(7, "pilot-both-0004", 2, 1)
    assert not np.allclose(z, z2) and not np.allclose(z, z3)


def test_generate_candidates_uses_per_candidate_noise(sched):
    torch.manual_seed(0)
    model = M.NoisePredictor().eval()
    scenes = [_scene(f"s{i}", hand=(0.10 + 0.02 * i, 0.5), seed=i) for i in range(3)]
    K = 4
    for sampler, S in (("ddpm", 64), ("ddim", 16)):
        paths = EV.generate_candidates("ddpm", model, scenes, K, sampler=sampler, S=S, sched=sched,
                                       eval_seed=3, repeat=1)
        assert paths.shape == (3, K, 16, 2) and paths.dtype == np.float64
        for i, sc in enumerate(scenes):
            for k in range(K):
                z, n = EV.candidate_noise(3, sc.scene_id, 1, k)
                cond = torch.tensor(DT.scene_condition(sc), dtype=torch.float32)[None]
                if sampler == "ddpm":
                    out = DF.sample_ddpm(model, cond, torch.tensor(z)[None], torch.tensor(n)[:, None], sched)
                else:
                    out = DF.sample_ddim(model, cond, torch.tensor(z)[None], sched, S)
                want = DT.z_to_path(out[0].double().numpy(), sc.hand_xy, sc.goal_xy)
                assert np.allclose(paths[i, k], want, rtol=1e-3, atol=2e-3), (sampler, i, k)
                assert np.array_equal(paths[i, k, 0], np.array(sc.hand_xy))
                assert np.array_equal(paths[i, k, -1], np.array(sc.goal_xy))
    with pytest.raises(ValueError):
        EV.generate_candidates("single", M.SingleMLP(), scenes, 2)
    with pytest.raises(ValueError):
        EV.generate_candidates("twohead", M.TwoHeadMLP(), scenes, 1)


def test_judge_scene_tags_and_selection():
    sc = make_scene(np.array([0.15, 0.25]), np.array([0.85, 0.30]), np.array([0.40, 0.0, 0.60, 0.35]),
                    scene_id="u", split="t", scene_type="up_only", scene_seed=1)
    demos = make_demos(sc)
    good_long = np.array(demos[3].path_16)   # 여유가 큰 시범 = 더 긴 경로
    good_short = np.array(demos[0].path_16)
    through = np.linspace(sc.hand_xy, sc.goal_xy, 16)            # 장애물 윗부분을 가로지름(쪽은 up)
    nan_path = good_short.copy(); nan_path[5, 0] = np.nan
    out_path = good_short.copy(); out_path[7, 1] = 1.2           # 테이블 밖
    low = np.concatenate([np.linspace(sc.hand_xy, (0.5, 0.10), 8), np.linspace((0.5, 0.10), sc.goal_xy, 8)])
    cands = np.stack([through, good_long, nan_path, good_short, out_path, low])
    r = EV.judge_scene(sc, cands)
    assert r["K"] == 6 and r["cand_valid"] == [False, True, False, True, False, False]
    assert r["cand_tags"][0] == ["obstacle"] and r["cand_side"][0] == "up"
    assert "nonfinite" in r["cand_tags"][2] and "table" in r["cand_tags"][4]
    assert r["cand_tags"][1] == [] and r["cand_tags"][3] == []
    # 닫힌 아래쪽으로 지나간 후보: 장애물 충돌 + 막힌 방향
    assert "obstacle" in r["cand_tags"][5] and "blocked_side" in r["cand_tags"][5]
    assert r["cand_side"][5] == "down"
    assert r["success"] is True and r["selected"] == 3 and r["selected_side"] == "up"
    assert r["selected_length"] == pytest.approx(demos[0].length, abs=1e-9)
    assert r["valid_sides"] == ["up"] and r["both_sides_covered"] is False
    assert r["same_side_repeat"] is False
    r2 = EV.judge_scene(sc, cands[[0, 2]])
    assert r2["success"] is False and r2["selected"] is None
    s = EV.summarize([r, r2])
    flat = SUMMARY_ALL(s)
    assert flat["n_scenes"] == 2 and flat["success_rate"] == pytest.approx(0.5)
    assert flat["candidate_valid_rate"] == pytest.approx(2 / 8)
