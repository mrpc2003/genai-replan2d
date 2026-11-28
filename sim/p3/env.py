"""P3 환경: Franka 운동학·충돌 구, 공통 검사기, IK, 경로 표현.

Isaac Sim 5.1에 들어 있는 Lula를 SimulationApp 없이 직접 불러 쓴다(sim/isaac_python.sh로 실행).
공통 검사기는 Lula의 충돌 구 정의(robot_descriptor.yaml)를 URDF 순운동학으로 묶음 계산한다.
Lula 값과의 일치는 check_env.py에서 확인한다. 단위는 m, rad. 로봇 받침은 원점, 바닥은 z=0이다.
"""
import json
import math
import os
import sys
# URDF는 서버에 설치된 Isaac Sim 배포본의 읽기 전용 파일이다(외부 입력이 아니다).
import xml.etree.ElementTree as ET  # nosec B405
from pathlib import Path

import numpy as np
import torch

# Isaac Sim 설치 위치. 서버 밖(Colab 등)에서는 P3_ISAAC_EXTS로 pip 설치본의 exts 경로를 준다.
EXTS = os.environ.get("P3_ISAAC_EXTS", "/workspace/mart_team2/isaac-sim/exts")
LULA_PATH = f"{EXTS}/isaacsim.robot_motion.lula/pip_prebundle"
MG = f"{EXTS}/isaacsim.robot_motion.motion_generation"
DESC_ISAAC = f"{MG}/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml"
# 충돌 구 정의. v1(기본)은 Isaac 배포본 그대로라 손가락 링크에 구가 없다. P3_COLLISION=fingers이면
# 손가락 충돌 메시를 덮는 구를 더한 사본(franka_descriptor_fingers.yaml)을 검사기·RRT·데이터 생성에 같이 쓴다.
COLLISION = os.environ.get("P3_COLLISION", "v1")
if COLLISION not in ("v1", "fingers"):
    raise RuntimeError(f"P3_COLLISION={COLLISION}")
DESC = DESC_ISAAC if COLLISION == "v1" else str(Path(__file__).resolve().parent / "franka_descriptor_fingers.yaml")
URDF = f"{MG}/motion_policy_configs/franka/lula_franka_gen.urdf"
RRT_CFG = f"{MG}/path_planner_configs/franka/rrt/franka_planner_config.yaml"
if LULA_PATH not in sys.path:
    sys.path.insert(0, LULA_PATH)
import lula  # noqa: E402

EE_FRAME = "right_gripper"
DOF = 7
H = 16                 # 경로 점 수(양 끝 포함). 모델은 내부 14점 × 7관절 = 98차원을 만든다.
Z_DIM = (H - 2) * DOF
COND_DIM = 2 * DOF + 5
MARGIN = 0.01          # 장애물 안전 여유(m). 충돌 구와 장애물 표면 사이 거리가 이보다 작으면 충돌
DQ_MAX = 0.02          # 조밀 검사 간격: 한 관절의 최대 변화(rad)
LIMIT_BUFFER = 0.05    # 시작·목표·경유 자세의 관절 한계 여유(rad)
# 손끝이 아래(z축 -z), 손 긴 축(손가락 벌림 축)이 y 방향인 자세. 시작·목표·시범 경로 모두 이 자세를 쓴다.
R_EE = np.diag([1.0, -1.0, -1.0])
GROUP_LINKS = ["panda_link0", "panda_link1", "panda_link2", "panda_link3", "panda_link4",
               "panda_link5", "panda_link6", "panda_link7", "panda_hand", "panda_leftfinger", "panda_rightfinger"]
# 서로 고정된 손과 두 손가락(손가락 관절은 설정 파일의 cspace_to_urdf_rules 값으로 고정)은 자기충돌 검사에서 뺀다.
RIGID_GROUP = {"panda_hand", "panda_leftfinger", "panda_rightfinger"}
SELF_ALWAYS_FRAC = 0.95  # MoveIt Setup Assistant의 "항상 충돌" 기준과 같은 95%
TAGS = ("nonfinite", "joint_limit", "obstacle", "ground", "self")
FAR_BOX = (5.0, 5.1, 5.0, 5.1, 0.1)  # 장애물이 없는 상태의 검사용


def _load_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def pose_apply(pose, local):
    return np.asarray(pose.rotation.matrix()) @ np.asarray(local, dtype=float) + np.asarray(pose.translation)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


class TorchFK:
    """URDF 사슬의 순운동학과 충돌 구 위치를 묶음으로 계산한다."""

    def __init__(self, sphere_items, device="cpu", dtype=torch.float64, fixed=None):
        fixed = fixed or {}
        root = ET.parse(URDF).getroot()  # nosec B314 (신뢰된 로컬 설치 파일)
        joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
                T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            a = j.find("axis")
            axis = [float(v) for v in a.get("xyz").split()] if a is not None else [0.0, 0.0, 1.0]
            joints[j.find("child").get("link")] = (j.get("name"), j.get("type"), j.find("parent").get("link"), T, axis)
        self.device, self.dtype = device, dtype
        order = []

        def add(link):
            if link in order or link not in joints:
                return
            add(joints[link][2])
            order.append(link)

        links_needed = {it[0] for it in sphere_items}
        for link in [l for l in GROUP_LINKS if l in links_needed or l == "panda_hand"] + [EE_FRAME]:
            add(link)
        self.steps = []
        for link in order:
            name, kind, parent, T, axis = joints[link]
            q_index = None
            if kind == "revolute":
                if axis != [0.0, 0.0, 1.0]:
                    raise RuntimeError(f"z축이 아닌 관절 {name}")
                q_index = int(name.replace("panda_joint", "")) - 1
            elif kind == "prismatic" and name in fixed:
                # 손가락 관절: 고정값만큼 관절 축 방향으로 평행 이동한 고정 관절로 본다.
                T = T.copy()
                T[:3, 3] += T[:3, :3] @ (np.asarray(axis, dtype=float) * float(fixed[name]))
            elif kind != "fixed":
                raise RuntimeError(f"지원하지 않는 관절 {name} {kind}")
            self.steps.append((link, parent, torch.tensor(T, device=device, dtype=dtype), q_index))
        links = [it[0] for it in sphere_items]
        self.n_spheres = len(links)
        self.sphere_centers = torch.tensor(np.stack([it[1] for it in sphere_items]), device=device, dtype=dtype)
        self.link_slots = {l: torch.tensor([i for i, x in enumerate(links) if x == l], device=device)
                           for l in GROUP_LINKS if l in links}

    def frames(self, q):
        q = torch.as_tensor(q, device=self.device, dtype=self.dtype)
        n = q.shape[0]
        eye = torch.eye(4, device=self.device, dtype=self.dtype).expand(n, 4, 4)
        out = {"base_link": eye}
        for link, parent, T, qi in self.steps:
            M = out.get(parent, eye) @ T
            if qi is not None:
                c, s = torch.cos(q[:, qi]), torch.sin(q[:, qi])
                R = torch.zeros(n, 4, 4, device=self.device, dtype=self.dtype)
                R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1] = c, -s, s, c
                R[:, 2, 2] = 1
                R[:, 3, 3] = 1
                M = M @ R
            out[link] = M
        return out

    def spheres(self, q):
        F = self.frames(q)
        n = F["base_link"].shape[0]
        P = torch.empty(n, self.n_spheres, 3, device=self.device, dtype=self.dtype)
        for link, slots in self.link_slots.items():
            M = F[link]
            c = self.sphere_centers[slots]
            P[:, slots] = torch.einsum("nij,sj->nsi", M[:, :3, :3], c) + M[:, None, :3, 3]
        return P

    def ee(self, q):
        return self.frames(q)[EE_FRAME][:, :3, 3]


def box_tensor(box, n, device, dtype=torch.float64):
    """장애물 하나(5,) 또는 자세별 장애물(n,5)을 (n,5) 텐서로 만든다."""
    if torch.is_tensor(box):
        b = box.to(device=device, dtype=dtype)
    else:
        b = torch.as_tensor(np.asarray(box, dtype=float), device=device, dtype=dtype)
    return b.expand(n, 5) if b.dim() == 1 else b


def box_sdf_t(P, box):
    """축 정렬 직육면체(x1, x2, y1, y2, h; z는 0~h)까지 부호 거리. P (N,S,3), box (5,) 또는 (N,5)."""
    b = box_tensor(box, P.shape[0], P.device, P.dtype) if not torch.is_tensor(box) else box.to(P).expand(P.shape[0], 5)
    c = torch.stack([(b[:, 0] + b[:, 1]) / 2, (b[:, 2] + b[:, 3]) / 2, b[:, 4] / 2], dim=1)[:, None]
    half = torch.stack([(b[:, 1] - b[:, 0]) / 2, (b[:, 3] - b[:, 2]) / 2, b[:, 4] / 2], dim=1)[:, None]
    d = (P - c).abs() - half
    return d.clamp(min=0).norm(dim=-1) + d.max(dim=-1).values.clamp(max=0)


class Arm:
    """Lula Franka 모델(IK·RRT·기준값)과 공통 검사기(묶음 FK)."""

    def __init__(self, self_matrix_path=None, device="cpu"):
        self.robot = lula.load_robot(DESC, URDF)
        self.kin = self.robot.kinematics()
        world = lula.create_world()
        self.world_view = world.add_world_view()
        self.insp = lula.create_robot_world_inspector(self.robot, self.world_view)
        self.radii_np = np.asarray(self.insp.collision_sphere_radii(), dtype=float)
        lim = [self.kin.c_space_coord_limits(i) for i in range(DOF)]
        self.lower = np.array([l.lower for l in lim])
        self.upper = np.array([l.upper for l in lim])
        desc = _load_yaml(DESC)
        self.default_q = np.asarray(desc["default_q"], dtype=float)
        self.vel = np.array([self.kin.c_space_coord_velocity_limit(i) for i in range(DOF)])
        self.fixed_joints = {r["name"]: float(r["value"]) for r in desc.get("cspace_to_urdf_rules", [])
                             if r.get("rule") == "fixed"}
        self.sphere_items = self._map_spheres(desc)
        self.sphere_group = np.array([GROUP_LINKS.index(l) for l, _ in self.sphere_items])
        self.device = torch.device(device)
        self.fk = TorchFK(self.sphere_items, device=self.device, fixed=self.fixed_joints)
        self.radii = torch.tensor(self.radii_np, device=self.device, dtype=torch.float64)
        self.not_link0 = torch.tensor(self.sphere_group > 0, device=self.device)
        self.lower_t = torch.tensor(self.lower, device=self.device, dtype=torch.float64)
        self.upper_t = torch.tensor(self.upper, device=self.device, dtype=torch.float64)
        self.pair_i = self.pair_j = None
        if self_matrix_path is not None:
            m = json.loads(Path(self_matrix_path).read_text())
            self.set_self_pairs(m["enabled_link_pairs"])

    # ---------- 충돌 구 ----------
    def _map_spheres(self, desc):
        """설정 파일의 구(링크, 중심, 반지름)를 Lula 검사기의 구 순서에 맞춘다."""
        items = []
        for entry in desc["collision_spheres"]:
            for link, spheres in entry.items():
                for s in spheres:
                    items.append((link, np.asarray(s["center"], dtype=float), float(s["radius"])))
        if len(items) != len(self.radii_np):
            raise RuntimeError(f"구 개수 불일치 {len(items)} != {len(self.radii_np)}")
        rng = np.random.default_rng(0)
        qs = [self.default_q, self.lower + rng.uniform(0.2, 0.8, DOF) * (self.upper - self.lower)]
        pos = [self.lula_spheres(q) for q in qs]
        mapped = [None] * len(items)
        for link, c, r in items:
            pred = [pose_apply(self.kin.pose(q, link), c) for q in qs]
            err = sum(np.linalg.norm(p - pp, axis=1) for p, pp in zip(pos, pred))
            err[np.abs(self.radii_np - r) > 1e-9] = np.inf
            for j, m in enumerate(mapped):
                if m is not None:
                    err[j] = np.inf
            j = int(np.argmin(err))
            if err[j] > 1e-6:
                raise RuntimeError(f"구 대응 실패: {link} {c} {r} err={err[j]}")
            mapped[j] = (link, c)
        return mapped

    def lula_spheres(self, q):
        return np.asarray(self.insp.collision_sphere_positions(np.asarray(q, dtype=float)), dtype=float)

    # ---------- 자기충돌 행렬 ----------
    def build_self_matrix(self, n_samples=20000, seed=0):
        """MoveIt Setup Assistant 방식: 인접 링크, 기본 자세에서 충돌, 무작위 자세 95% 이상 충돌 쌍을 끈다."""
        ii, jj = np.triu_indices(len(self.radii_np), 1)
        ga, gb = self.sphere_group[ii], self.sphere_group[jj]
        cross = ga != gb
        ii, jj, ga, gb = ii[cross], jj[cross], ga[cross], gb[cross]
        rsum = torch.tensor(self.radii_np[ii] + self.radii_np[jj], device=self.device)
        pairs = sorted({(int(min(a, b)), int(max(a, b))) for a, b in zip(ga, gb)})
        masks = {p: torch.tensor(((ga == p[0]) & (gb == p[1])) | ((ga == p[1]) & (gb == p[0])), device=self.device)
                 for p in pairs}

        def link_hits(Q):
            P = self.fk.spheres(Q)
            d = (P[:, ii] - P[:, jj]).norm(dim=-1) < rsum
            return {p: d[:, m].any(dim=1).cpu().numpy() for p, m in masks.items()}

        default_hits = link_hits(self.default_q[None])
        rng = np.random.default_rng(seed)
        counts = {p: 0 for p in pairs}
        for start in range(0, n_samples, 5000):
            n = min(5000, n_samples - start)
            Q = self.lower + rng.uniform(0, 1, (n, DOF)) * (self.upper - self.lower)
            for p, v in link_hits(Q).items():
                counts[p] += int(v.sum())
        rows, enabled = [], []
        for (a, b) in pairs:
            frac = counts[(a, b)] / n_samples
            if b - a <= 1 or {GROUP_LINKS[a], GROUP_LINKS[b]} <= RIGID_GROUP:
                reason = "adjacent"
            elif bool(default_hits[(a, b)][0]):
                reason = "default"
            elif frac >= SELF_ALWAYS_FRAC:
                reason = "always"
            else:
                reason = "enabled"
                enabled.append([a, b])
            rows.append(dict(a=GROUP_LINKS[a], b=GROUP_LINKS[b], random_collision_frac=round(frac, 4), status=reason))
        return dict(method="MoveIt Setup Assistant 방식(인접/기본자세/무작위 95% 이상 충돌 쌍 제외)",
                    n_samples=n_samples, seed=seed, enabled_link_pairs=enabled, pairs=rows)

    def set_self_pairs(self, enabled):
        enabled = {tuple(sorted(p)) for p in enabled}
        ii, jj = np.triu_indices(len(self.radii_np), 1)
        keep = np.array([tuple(sorted((int(a), int(b)))) in enabled
                         for a, b in zip(self.sphere_group[ii], self.sphere_group[jj])])
        self.pair_i = torch.tensor(ii[keep], device=self.device)
        self.pair_j = torch.tensor(jj[keep], device=self.device)
        self.pair_r = self.radii[self.pair_i] + self.radii[self.pair_j]

    # ---------- 공통 검사기 ----------
    def config_flags(self, Q, box, margin=MARGIN):
        """자세 묶음 Q (N,7)의 위반 표시(dict of bool tensor)와 장애물 여유(N,)."""
        Q = torch.as_tensor(Q, device=self.device, dtype=torch.float64)
        finite = torch.isfinite(Q).all(dim=1)
        Qs = torch.where(finite[:, None], Q, torch.zeros_like(Q))
        out = {"nonfinite": ~finite}
        out["joint_limit"] = finite & ((Qs < self.lower_t - 1e-9) | (Qs > self.upper_t + 1e-9)).any(dim=1)
        P = self.fk.spheres(Qs)
        clear = (box_sdf_t(P, box) - self.radii).min(dim=1).values
        out["obstacle"] = finite & (clear < margin)
        out["ground"] = finite & ((P[..., 2] - self.radii)[:, self.not_link0] < 0).any(dim=1)
        if self.pair_i is not None:
            d = (P[:, self.pair_i] - P[:, self.pair_j]).norm(dim=-1) - self.pair_r
            out["self"] = finite & (d < 0).any(dim=1)
        else:
            out["self"] = torch.zeros_like(finite)
        clear = torch.where(finite, clear, torch.full_like(clear, float("nan")))
        return out, clear

    def densify_batch(self, W):
        """W (B,H,7): 각 선분을 ceil(max|Δq|/DQ_MAX) 등분한 조밀 점. 짧은 선분은 끝점을 반복한다."""
        W = torch.as_tensor(W, device=self.device, dtype=torch.float64)
        W = torch.where(torch.isfinite(W), W, torch.zeros_like(W))
        a, b = W[:, :-1], W[:, 1:]
        # 관절 전체 범위보다 긴 선분은 한쪽 끝이 반드시 한계 밖이라 어차피 무효다. 분할 수를 그 범위로 막는다.
        n_cap = math.ceil(float((self.upper - self.lower).max()) / DQ_MAX)
        n = torch.ceil((b - a).abs().amax(dim=-1) / DQ_MAX).clamp(min=1, max=n_cap)
        N = int(n.max().item())
        k = torch.arange(1, N + 1, device=self.device, dtype=torch.float64)
        t = (k[None, None] / n[..., None]).clamp(max=1.0)
        D = a[:, :, None] + t[..., None] * (b - a)[:, :, None]
        D = torch.cat([W[:, :1], D.reshape(W.shape[0], -1, DOF)], dim=1)
        return D, n

    def check_paths(self, W, box, margin=MARGIN, chunk=40000):
        """경로 묶음 W (B,H,7) 판정. box는 공통 (5,) 또는 경로별 (B,5).
        반환: valid (B,), tags (B,5), min_clear (B,), length (B,)."""
        W = torch.as_tensor(W, device=self.device, dtype=torch.float64)
        B = W.shape[0]
        nonfinite = ~torch.isfinite(W).reshape(B, -1).all(dim=1)
        D, _ = self.densify_batch(W)
        M = D.shape[1]
        flat = D.reshape(-1, DOF)
        bx = box_tensor(box, B, self.device)[:, None].expand(B, M, 5).reshape(-1, 5)
        flags = {t: [] for t in TAGS}
        clears = []
        for s in range(0, flat.shape[0], chunk):
            f, c = self.config_flags(flat[s:s + chunk], bx[s:s + chunk], margin)
            for t in TAGS:
                flags[t].append(f[t])
            clears.append(c)
        tags = torch.stack([torch.cat(flags[t]).reshape(B, M).any(dim=1) for t in TAGS], dim=1)
        tags[:, 0] |= nonfinite
        tags[nonfinite, 1:] = False
        clear = torch.cat(clears).reshape(B, M).amin(dim=1)
        clear[nonfinite] = float("nan")
        Wf = torch.where(torch.isfinite(W), W, torch.zeros_like(W))
        length = (Wf[:, 1:] - Wf[:, :-1]).norm(dim=-1).sum(dim=1)
        length[nonfinite] = float("nan")
        return ~tags.any(dim=1), tags, clear, length

    def route_mode(self, W, box):
        """손끝이 장애물 y 구간을 지날 때 위(over), 앞(near), 그 밖(other). box는 (5,) 또는 (B,5)."""
        D, _ = self.densify_batch(W)
        B, M, _ = D.shape
        b = box_tensor(box, B, self.device)
        x1, y1, y2, h = b[:, 0:1], b[:, 2:3], b[:, 3:4], b[:, 4:5]
        E = self.fk.ee(D.reshape(-1, DOF)).reshape(B, M, 3)
        inside = (E[..., 1] >= y1) & (E[..., 1] <= y2)
        none = ~inside.any(dim=1)
        if none.any():
            k = (E[..., 1] - (y1 + y2) / 2).abs().argmin(dim=1)  # (B,)
            inside[none, k[none]] = True
        big = torch.full_like(E[..., 0], float("inf"))
        near = torch.where(inside, E[..., 0], -big).amax(dim=1) < x1[:, 0]
        over = torch.where(inside, E[..., 2], big).amin(dim=1) > h[:, 0]
        modes = np.where(near.cpu().numpy(), "near", np.where(over.cpu().numpy(), "over", "other"))
        return modes.tolist()

    # ---------- 운동학 ----------
    def ee(self, q):
        return np.asarray(self.kin.pose(np.asarray(q, dtype=float), EE_FRAME).translation, dtype=float)

    def ik(self, pos, seeds, rot=R_EE, seed=0, buffer=LIMIT_BUFFER):
        cfg = lula.CyclicCoordDescentIkConfig()
        cfg.cspace_seeds = [np.asarray(s, dtype=float) for s in seeds]
        cfg.sampling_seed = int(seed)
        res = lula.compute_ik_ccd(self.kin, lula.Pose3(lula.Rotation3(np.asarray(rot, dtype=float)),
                                                       np.asarray(pos, dtype=float)), EE_FRAME, cfg)
        if not res.success:
            return None
        q = np.asarray(res.cspace_position, dtype=float)
        if ((q < self.lower + buffer) | (q > self.upper - buffer)).any():
            return None
        return q

    # ---------- 정규화 ----------
    def q_norm(self, q):
        return 2 * (np.asarray(q) - self.lower) / (self.upper - self.lower) - 1

    def q_denorm(self, z):
        return (np.asarray(z) + 1) / 2 * (self.upper - self.lower) + self.lower


def box_cond(box):
    x1, x2, y1, y2, h = box
    return np.array([(x1 - 0.45) / 0.35, (x2 - 0.45) / 0.35, y1 / 0.4, y2 / 0.4, (h - 0.45) / 0.35])


def polyline_to_h(points, n=H):
    """경유점 꺾은선을 길이 비례로 n점에 배분한다(경유점은 그대로 포함)."""
    P = [np.asarray(p, dtype=float) for p in points]
    L = np.array([np.linalg.norm(b - a) for a, b in zip(P[:-1], P[1:])])
    seg = len(L)
    k = np.ones(seg, dtype=int)
    rest = (n - 1) - seg
    if rest < 0:
        raise ValueError("경유점이 너무 많다")
    share = L / L.sum() * rest if L.sum() > 0 else np.full(seg, rest / seg)
    k += np.floor(share).astype(int)
    left = (n - 1) - k.sum()
    for i in np.argsort(-(share - np.floor(share)))[:left]:
        k[i] += 1
    out = [P[0]]
    for a, b, m in zip(P[:-1], P[1:], k):
        for t in range(1, m + 1):
            out.append(a + (b - a) * t / m)
    return np.stack(out)
