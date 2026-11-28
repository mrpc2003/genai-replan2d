"""P3 공통 평가: 후보 생성, 공통 검사기 판정, 계획 함수 한 번의 계측, Lula RRT 기준선.

계획 함수 한 번 = 이전 경로(시작→목표 직선) 검사 → 무효면 조건·난수 준비, 후보 생성, 전체 조밀 검사,
최단 유효 후보 선택. 시간은 이 전체를 잰다(2D E3·E4와 같은 정의).
"""
import time
import zlib

import numpy as np
import torch

import env
import p3data
from replan2d.diffusion import sample_ddim, sample_ddpm

MODE_IDX = {"over": 0, "near": 1}


def _sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def cand_noise(eval_seed, scene_id, k, T=64, D=env.Z_DIM):
    rng = np.random.default_rng([eval_seed, zlib.crc32(scene_id.encode()), k])
    return rng.standard_normal(D).astype(np.float32), rng.standard_normal((T, D)).astype(np.float32)


@torch.no_grad()
def generate_z(kind, model, cond, K, *, sampler="ddpm", S=64, sched=None, start=None, step_noise=None):
    """cond (N,19) → z (N,K,98). ddpm은 start (N*K,98), step_noise (T,N*K,98)를 받는다."""
    N = cond.shape[0]
    if kind == "ddpm":
        c = cond.repeat_interleave(K, dim=0)
        if sampler == "ddpm":
            z = sample_ddpm(model, c, start, step_noise, sched)
        else:
            z = sample_ddim(model, c, start, sched, S)
        return z.reshape(N, K, env.Z_DIM)
    out = model(cond)
    return out.reshape(N, -1, env.Z_DIM)


def judge(arm, W, boxes):
    """W (N,K,H,7) 텐서, boxes (N,5). 후보별 유효·길이·여유·방식."""
    N, K = W.shape[:2]
    flat = W.reshape(N * K, env.H, env.DOF)
    bx = torch.as_tensor(np.repeat(np.asarray(boxes, dtype=float), K, axis=0), device=arm.device, dtype=torch.float64)
    valid, tags, clear, length = arm.check_paths(flat, bx)
    modes = np.array(arm.route_mode(flat, bx)).reshape(N, K)
    return (valid.reshape(N, K).cpu().numpy(), tags.reshape(N, K, -1).cpu().numpy(),
            clear.reshape(N, K).cpu().numpy(), length.reshape(N, K).cpu().numpy(), modes)


def summarize_val(valid, modes, kinds):
    succ = valid.any(axis=1)
    both = kinds == "both"
    cover = np.array([valid[i][modes[i] == "over"].any() and valid[i][modes[i] == "near"].any()
                      for i in range(len(valid))])
    return dict(success=float(succ.mean()), cand_valid=float(valid.mean()),
                cover_both=float(cover[both].mean()) if both.any() else None)


# E2와 같은 체크포인트 선택 기준 구성. 반복은 후보 난수만 바꾼다(단일 MLP는 결정적이라 1회).
BASE = {"ddpm": dict(K=2, repeats=3), "single": dict(K=1, repeats=1), "twohead": dict(K=2, repeats=1)}
VAL_EVAL_SEED = 2611


@torch.no_grad()
def val_success(arm, model, kind, va, sched, dev, K=None, repeats=None, sampler="ddpm", S=64,
                seed=VAL_EVAL_SEED, chunk=250):
    """체크포인트 판정용 val 평가. 반복 평균 성공률과 진단값을 돌려준다."""
    K = K or BASE[kind]["K"]
    repeats = repeats or BASE[kind]["repeats"]
    rows = []
    for r in range(repeats):
        gen = torch.Generator(device=dev).manual_seed(seed + 1000 * r)
        V, M, L = [], [], []
        for s in range(0, va.n, chunk):
            cond = va.cond[s:s + chunk].to(dev)
            n = cond.shape[0]
            start = step = None
            if kind == "ddpm":
                start = torch.randn((n * K, env.Z_DIM), generator=gen, device=dev)
                step = torch.randn((64, n * K, env.Z_DIM), generator=gen, device=dev)
            z = generate_z(kind, model, cond, K, sampler=sampler, S=S, sched=sched, start=start, step_noise=step)
            W = torch.stack([p3data.z_to_paths_t(arm, z[i], va.raw["qs"][s + i], va.raw["qg"][s + i])
                             for i in range(n)])
            v, _, _, length, m = judge(arm, W, va.raw["box"][s:s + n])
            V.append(v)
            M.append(m)
            L.append(length)
        v, m, length = np.concatenate(V), np.concatenate(M), np.concatenate(L)
        row = summarize_val(v, m, va.raw["kind"])
        best = np.where(v, length, np.inf).min(axis=1)
        row["sel_len_mean"] = float(best[np.isfinite(best)].mean()) if np.isfinite(best).any() else None
        rows.append(row)
    out = {k: float(np.mean([r[k] for r in rows])) if rows[0][k] is not None else None for k in rows[0]}
    out["success_by_repeat"] = [r["success"] for r in rows]
    return out


class ModelPlanner:
    """학습 모델 계획기(GPU). plan(scene)이 계획 함수 한 번이다."""

    def __init__(self, arm, kind, model, sched, K, sampler="ddpm", S=64, eval_seed=0, dev="cuda"):
        self.arm, self.kind, self.model, self.sched = arm, kind, model, sched
        self.K, self.sampler, self.S, self.eval_seed, self.dev = K, sampler, S, eval_seed, torch.device(dev)

    def plan(self, sc, repeat=0):
        arm, dev, K = self.arm, self.dev, self.K
        _sync(dev)
        t0 = time.perf_counter()
        prev = torch.as_tensor(np.linspace(sc["qs"], sc["qg"], env.H)[None], device=dev)
        pv = arm.check_paths(prev, sc["box"])[0]
        if bool(pv[0]):
            _sync(dev)
            return dict(called=False, total_ms=(time.perf_counter() - t0) * 1e3, success=True), prev[0].cpu().numpy()
        cond = torch.as_tensor(p3data.cond_of(arm, sc["qs"], sc["qg"], sc["box"])[None], device=dev)
        start = step = None
        if self.kind == "ddpm":
            nz = [cand_noise(self.eval_seed + 1000 * repeat, sc["scene_id"], k) for k in range(K)]
            start = torch.as_tensor(np.stack([a for a, _ in nz]), device=dev)
            step = torch.as_tensor(np.stack([b for _, b in nz], axis=1), device=dev)
        tg = time.perf_counter()
        z = generate_z(self.kind, self.model, cond, K, sampler=self.sampler, S=self.S, sched=self.sched,
                       start=start, step_noise=step)
        W = p3data.z_to_paths_t(arm, z[0], sc["qs"], sc["qg"])
        _sync(dev)
        gen_ms = (time.perf_counter() - tg) * 1e3
        valid, tags, clear, length = arm.check_paths(W, sc["box"])
        valid = valid.cpu().numpy()
        length = length.cpu().numpy()
        sel = None
        for i in np.flatnonzero(valid):
            if sel is None or length[i] < length[sel] - 1e-12:
                sel = int(i)
        _sync(dev)
        total = (time.perf_counter() - t0) * 1e3
        modes = arm.route_mode(W, sc["box"])
        Wn = W.cpu().numpy()
        rec = dict(called=True, total_ms=total, gen_ms=gen_ms, n_cand=K, n_valid=int(valid.sum()),
                   success=sel is not None, nonfinite_any=bool(tags[:, 0].any()),
                   cand_mode=modes, cand_valid=valid.tolist(), cand_tags=tags.cpu().numpy().tolist(),
                   selected=sel, selected_mode=modes[sel] if sel is not None else None,
                   selected_length=float(length[sel]) if sel is not None else None,
                   selected_clear=float(clear[sel]) if sel is not None else None,
                   valid_modes=sorted({m for m, v in zip(modes, valid) if v}))
        return rec, (Wn[sel] if sel is not None else None)


class RRTPlanner:
    """Lula RRT(Isaac Sim 기본 Franka 설정). 장애물은 여유만큼 키워 넣고, 바닥판을 둔다.

    RRT 결과도 같은 공통 검사기로 판정한다. 무효면 남은 시간 안에서 시드를 바꿔 다시 계획한다
    (최대 max_ms, 최대 max_tries). 계측은 CPU 단일 스레드 wall time이다.
    """

    def __init__(self, arm, max_ms=1000.0, max_tries=8, ground_top=None, check_dev="cpu"):
        import lula
        self.lula, self.arm = lula, arm
        self.max_ms, self.max_tries = max_ms, max_tries
        self.world = lula.create_world()
        self.view = self.world.add_world_view()
        if ground_top is not None:  # 바닥판(선택). 기본은 없음: 바닥 위반은 공통 검사기에서 걸러 재시도한다.
            ground = lula.create_obstacle(lula.Obstacle.Type.CUBE)
            ground.set_attribute(lula.Obstacle.Attribute.SIDE_LENGTHS, np.array([4.0, 4.0, 0.2]))
            self.world.add_obstacle(ground, lula.Pose3.from_translation(np.array([0.0, 0.0, ground_top - 0.1])))
        self.handle = None
        self.planner = lula.create_motion_planner(env.RRT_CFG, arm.robot, self.view)
        self.check_arm = arm if str(arm.device) == check_dev else env.Arm(None, device=check_dev)
        if self.check_arm is not arm:
            self.check_arm.pair_i, self.check_arm.pair_j = arm.pair_i.to(check_dev), arm.pair_j.to(check_dev)
            self.check_arm.pair_r = arm.pair_r.to(check_dev)

    def set_box(self, box):
        lula = self.lula
        if self.handle is not None:
            self.world.remove_obstacle(self.handle)
        x1, x2, y1, y2, h = [float(v) for v in box]
        m = env.MARGIN
        cube = lula.create_obstacle(lula.Obstacle.Type.CUBE)
        cube.set_attribute(lula.Obstacle.Attribute.SIDE_LENGTHS, np.array([x2 - x1 + 2 * m, y2 - y1 + 2 * m, h + 2 * m]))
        self.handle = self.world.add_obstacle(cube, lula.Pose3.from_translation(
            np.array([(x1 + x2) / 2, (y1 + y2) / 2, h / 2])))
        self.view.update()
        self.planner.update_world_view()

    def plan(self, sc, repeat=0):
        arm = self.check_arm
        self.set_box(sc["box"])          # 장면 준비(계측 밖). 2D에서 장면 생성이 계측 밖인 것과 같다.
        t0 = time.perf_counter()
        prev = np.linspace(sc["qs"], sc["qg"], env.H)[None]
        if bool(arm.check_paths(prev, sc["box"])[0][0]):
            return dict(called=False, total_ms=(time.perf_counter() - t0) * 1e3, success=True), prev[0]
        base = zlib.crc32(sc["scene_id"].encode()) % 1_000_000 + 1 + 7919 * repeat
        tries, found, rec_tags = 0, 0, []
        out = None
        while tries < self.max_tries and (time.perf_counter() - t0) * 1e3 < self.max_ms:
            self.planner.set_param("seed", int(base + tries))
            r = self.planner.plan_to_cspace_target(np.asarray(sc["qs"], dtype=float), np.asarray(sc["qg"], dtype=float))
            tries += 1
            if not r.path_found:
                rec_tags.append("not_found")
                continue
            found += 1
            P = np.asarray(r.path, dtype=float)
            v, tags, clear, length = arm.check_paths(P[None], sc["box"])
            if bool(v[0]):
                out = (P, float(length[0]), float(clear[0]), arm.route_mode(P[None], sc["box"])[0])
                break
            rec_tags.append("+".join(t for t, f in zip(env.TAGS, tags[0].tolist()) if f))
        total = (time.perf_counter() - t0) * 1e3
        rec = dict(called=True, total_ms=total, tries=tries, found=found, fail_tags=rec_tags, success=out is not None,
                   n_waypoints=int(len(out[0])) if out else None, selected_length=out[1] if out else None,
                   selected_clear=out[2] if out else None, selected_mode=out[3] if out else None)
        return rec, (out[0] if out else None)
