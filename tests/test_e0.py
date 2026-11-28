import hashlib
import numpy as np
import pytest
import matplotlib.pyplot as plt
from replan2d.config import R, TOL
from replan2d.geometry import (segment_hits_rect, check_path, inflate, segment_rect_distance,
                               min_clearance, route_side, path_length)
from replan2d.scene import (Scene, straight_path, generate_scene, mirror_scene,
                            is_accepted, make_scene)
from replan2d.demos import Demo, resample_polyline, make_demos
from replan2d.planner import plan_geometric
from replan2d.io import write_jsonl, read_jsonl, sha256_file
from replan2d.viz import plot_scene


def test_segment_collision():
    rect = np.array([0.3, 0.3, 0.7, 0.7])
    assert segment_hits_rect([0.1, 0.5], [0.9, 0.5], rect)
    assert segment_hits_rect([0.1, 0.3], [0.9, 0.3], rect)
    assert segment_hits_rect([0.3, 0.3], [0.3, 0.3], rect)
    assert not segment_hits_rect([0.1, 0.1], [0.1, 0.1], rect)
    assert segment_hits_rect([np.nan, 0], [0, 0], rect)
    for offset, expected in [(0, True), (0.5*TOL, True), (2*TOL, False)]:
        assert segment_hits_rect([0.1, 0.3-offset], [0.3-offset, 0.3-offset], rect) == expected


def test_check_order_and_boundaries():
    obs = [0.4, 0.4, 0.6, 0.6]
    assert check_path([[0, 0]], obs).reasons == ('shape',)
    p = straight_path([0.1, 0.2], [0.9, 0.2])
    p[4, 0] = np.nan
    assert check_path(p, obs).reasons == ('nonfinite',)
    p = straight_path([R+TOL, 0.5], [0.9, 0.5])
    c = check_path(p, obs, start=[0.1, 0.5])
    assert c.reasons == ('endpoint', 'table', 'obstacle')
    assert c.bad_points == (0,) and c.first_bad_segment is not None
    p = straight_path([R+2*TOL, 0.2], [0.9, 0.2])
    assert check_path(p, obs, p[0], p[-1]).valid
    assert check_path(p, obs, goal=[0.8, 0.2]).reasons == ('endpoint',)


def test_distance_and_sides():
    rect = [0.3, 0.3, 0.7, 0.7]
    assert segment_rect_distance([0, 0.5], [1, 0.5], rect) == 0
    assert segment_rect_distance([0, 0], [0, 0], rect) == pytest.approx(np.sqrt(0.18))
    obs = [0.4, 0.4, 0.6, 0.6]
    assert route_side([[0.5, 0.3], [0.5, 0.7]], obs) == 'mixed'
    assert route_side([[0.1, 0.2], [0.2, 0.3]], obs) == 'none'
    assert min_clearance([[0.01, 0.2], [0.1, 0.2]], obs) == pytest.approx(-0.01)


def test_resampling():
    v = np.array([[0.1, 0.1], [0.3, 0.1], [0.3, 0.1], [0.9, 0.1]])
    out = resample_polyline(v)
    assert out.shape == (16, 2)
    assert np.array_equal(out[0], v[0]) and np.array_equal(out[-1], v[-1])
    assert any(np.array_equal(p, v[1]) for p in out)
    assert sum(p[0] < 0.3 for p in out) == 4
    with pytest.raises(ValueError):
        resample_polyline(np.column_stack((np.arange(17), np.arange(17))))
    with pytest.raises(ValueError):
        resample_polyline([[0, 0], [0, 0]])


def test_generation_demo_planner_and_mirror():
    for seed in range(200):
        for kind in ('both', 'up_only'):
            scene = generate_scene(seed, kind, 'id' if seed % 2 == 0 else 'ood', scene_id=str(seed), split='test')
            assert is_accepted(scene.hand_xy, scene.goal_xy, scene.obstacle_after, kind)
            assert Scene.from_dict(scene.to_dict()) == scene
            if seed == 0:
                assert scene == generate_scene(seed, kind, 'id', scene_id=str(seed), split='test')
            demos = make_demos(scene)
            assert len(demos) == 4
            assert [d.route_side for d in demos] == (['up', 'up', 'down', 'down'] if kind == 'both' else ['up']*4)
            result = plan_geometric(scene.hand_xy, scene.goal_xy, scene.obstacle_after)
            assert result.success
            assert check_path(result.path_16, scene.obstacle_after, scene.hand_xy, scene.goal_xy).valid
            for demo in demos:
                assert Demo.from_dict(demo.to_dict()) == demo
                assert check_path(demo.path_16, scene.obstacle_after, scene.hand_xy, scene.goal_xy).valid
                assert result.length <= demo.length + 1e-9
            if kind == 'up_only':
                mirrored = mirror_scene(scene, scene_id='mirror')
                assert mirrored.feasible_sides == ['down']
                assert np.allclose(mirror_scene(mirrored, scene_id='back').obstacle_after, scene.obstacle_after, atol=1e-12, rtol=0)
                assert np.allclose(mirror_scene(mirrored, scene_id='back').hand_xy, scene.hand_xy, atol=1e-12, rtol=0)
                assert [d.teacher_margin for d in make_demos(mirrored)] == pytest.approx([d.teacher_margin for d in demos], abs=1e-15)


def test_io_and_plot(tmp_path):
    scene = make_scene([0.1, 0.5], [0.9, 0.5], [0.4, 0.3, 0.6, 0.7], scene_id='한글', split='test', scene_type='handmade')
    path = tmp_path / 'nested' / 'records.jsonl'
    write_jsonl(path, [scene.to_dict()])
    assert read_jsonl(path) == [scene.to_dict()]
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    fig, ax = plt.subplots()
    plot_scene(ax, scene, paths=[scene.nominal_path], labels=['path'], colors=['red'], title='test')
    fig.savefig(tmp_path / 'scene.png')
    plt.close(fig)
