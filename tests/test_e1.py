"""E1 데이터, 확산, 학습과 평가 계약 검사."""
import numpy as np
import pytest
import torch
from replan2d.data import (SPLIT_SPECS, PAIR_SEED_OFFSET, DemoSet, build_split,
                           path_to_z, z_to_path)
from replan2d.diffusion import (cosine_schedule, q_sample, predict_z0, ddim_timesteps,
                                sample_ddpm, sample_ddim)
from replan2d.models import build_model, count_parameters
from replan2d.train import TrainConfig, train, load_checkpoint
from replan2d.evaluate import candidate_noise, generate_candidates, judge_scene, summarize


@pytest.fixture(scope='module')
def pilot():
    return build_split('pilot')


def test_split(pilot):
    scenes, demos, stats = pilot
    assert len(scenes) == 200 and len(demos) == 800
    assert stats['scene_types']['both']['count'] == 100
    assert all(scenes[i].parent_scene_id == scenes[i + 1].parent_scene_id
               for i in range(100, 200, 2))
    other = build_split('pilot')
    assert [s.to_dict() for s in scenes] == [s.to_dict() for s in other[0]]
    assert [d.to_dict() for d in demos] == [d.to_dict() for d in other[1]]
    seeds = []
    for spec in SPLIT_SPECS.values():
        seeds.extend(range(spec['seed_base'], spec['seed_base'] + spec['n_both']))
        seeds.extend(range(spec['seed_base'] + PAIR_SEED_OFFSET,
                           spec['seed_base'] + PAIR_SEED_OFFSET + spec['n_pair']))
    assert len(seeds) == len(set(seeds))


def test_paths(pilot):
    p = np.array(pilot[1][0].path_16)
    restored = z_to_path(path_to_z(p), p[0], p[-1])
    np.testing.assert_allclose(restored, p, atol=1e-12)
    assert restored[0].tobytes() == p[0].tobytes()
    assert restored[-1].tobytes() == p[-1].tobytes()


def test_diffusion():
    sched = cosine_schedule()
    assert len(sched.betas) == 64 and sched.betas[-1] == 0.999
    assert (sched.betas > 0).all() and (sched.alpha_bars.diff() < 0).all()
    z = torch.randn(8, 28)
    eps = torch.randn_like(z)
    idx = torch.arange(8) * 8
    torch.testing.assert_close(predict_z0(q_sample(z, idx, eps, sched), idx, eps, sched), z,
                               atol=1e-5, rtol=1e-5)
    assert ddim_timesteps(64, 8) == [56, 48, 40, 32, 24, 16, 8, 0]
    with pytest.raises(ValueError):
        ddim_timesteps(64, 10)
    model = build_model('ddpm')
    cond, start, noise = torch.randn(2, 8), torch.randn(2, 28), torch.randn(64, 2, 28)
    for sampler in (lambda: sample_ddpm(model, cond, start, noise, sched, return_trajectory=True),
                    lambda: sample_ddim(model, cond, start, sched, 8, return_trajectory=True)):
        result, traj = sampler()
        assert result.shape == (2, 28) and len(traj) in (64, 8)
        assert torch.equal(result, sampler()[0])


@pytest.mark.parametrize('kind,count,shape', [
    ('ddpm', 156444, (2, 28)), ('single', 141084, (2, 28)),
    ('twohead', 148280, (2, 2, 28)),
])
def test_model(kind, count, shape):
    model = build_model(kind)
    output = (model(torch.zeros(2, 28), torch.zeros(2, dtype=torch.long), torch.zeros(2, 8))
              if kind == 'ddpm' else model(torch.zeros(2, 8)))
    assert output.shape == shape and count_parameters(model) == count


@pytest.mark.parametrize('kind', ['ddpm', 'single', 'twohead'])
def test_train(kind, pilot, tmp_path):
    torch.set_num_threads(1)
    dataset = DemoSet(*pilot[:2]).subset(range(8))
    cfg = TrainConfig(kind, 11, updates=60, batch_size=8, ckpt_every=30)
    train(cfg, dataset, tmp_path / 'a', val_set=dataset)
    train(cfg, dataset, tmp_path / 'b', val_set=dataset)
    a, ca = load_checkpoint(tmp_path / 'a' / 'last.pt')
    b, cb = load_checkpoint(tmp_path / 'b' / 'last.pt')
    assert ca['update'] == cb['update'] == 60
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    assert (tmp_path / 'a' / 'rng_state.pt').exists()
    assert (tmp_path / 'a' / 'val_log.jsonl').exists()


def test_evaluation(pilot):
    scenes = pilot[0][:2]
    model = build_model('single')
    paths = generate_candidates('single', model, scenes, 1)
    assert paths.shape == (2, 1, 16, 2)
    with pytest.raises(ValueError):
        generate_candidates('single', model, scenes, 2)
    results = [judge_scene(s, p) for s, p in zip(scenes, paths)]
    assert summarize(results)['overall']['n_scenes'] == 2
    x, y = candidate_noise(0, scenes[0].scene_id, 0, 0)
    x2, y2 = candidate_noise(0, scenes[0].scene_id, 0, 0)
    assert np.array_equal(x, x2) and np.array_equal(y, y2)
