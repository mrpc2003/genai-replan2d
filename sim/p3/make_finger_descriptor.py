"""손가락 충돌 구를 더한 Lula 설정 파일(franka_descriptor_fingers.yaml)을 만든다(R1, v2 충돌 모델).

Isaac 배포본 robot_descriptor.yaml에는 panda_hand까지만 구가 있고 손가락 링크에는 없다. Isaac 재생에서 검사를
통과한 경로의 손가락이 벽에 닿은 원인이다(notes/experiment_log.md, R1). 이 스크립트는
1) URDF가 쓰는 손가락 충돌 메시(finger.stl)의 볼록 껍질 안팎 점을 뽑고,
2) 손가락 길이 방향으로 구 4개를 놓아 모든 점이 어느 한 구 안에 들도록 반지름을 정한 뒤 mm 단위로 올리고,
3) 원본 파일에 panda_leftfinger·panda_rightfinger 구를 붙이고 손가락 관절 고정값을 Isaac 재생과 같은 값으로 바꾼다.
오른손가락 충돌 메시는 URDF에서 z축으로 180도 돌아가 있으므로 구 중심의 x, y 부호를 바꾼다.

사용: python sim/p3/make_finger_descriptor.py --src <Isaac robot_descriptor.yaml> --stl <finger.stl> \
        --finger-open <Isaac 재생의 손가락 관절값(m)> --out sim/p3/franka_descriptor_fingers.yaml
numpy만 쓴다(Lula 불필요).
"""
import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np

N_SPHERES = 4
Z_RANGE = (0.008, 0.046)  # 손가락 링크 프레임에서 구 중심을 놓는 z 구간(메시 z는 0~0.054 m)


def read_stl(path):
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    if len(b) != 84 + 50 * n:
        raise ValueError("이진 STL이 아니다")
    return np.array([struct.unpack("<12f", b[84 + 50 * i:84 + 50 * i + 48])[3:] for i in range(n)]).reshape(n, 3, 3)


def sample_points(T, n=200000, seed=0):
    """표면 균등 점 + 정점 2~4개의 볼록 결합(볼록 껍질 내부) + 정점. 볼록 껍질은 메시를 포함하므로 보수적이다."""
    rng = np.random.default_rng(seed)
    V = np.unique(T.reshape(-1, 3).round(6), axis=0)
    u = rng.random((n, 2))
    m = u.sum(1) > 1
    u[m] = 1 - u[m]
    ti = rng.integers(len(T), size=n)
    S = T[ti, 0] + u[:, :1] * (T[ti, 1] - T[ti, 0]) + u[:, 1:] * (T[ti, 2] - T[ti, 0])
    k = rng.integers(2, 5, size=n)
    inner = np.empty((n, 3))
    for i in range(n):
        idx = rng.choice(len(V), k[i], replace=False)
        inner[i] = rng.dirichlet(np.ones(k[i])) @ V[idx]
    return np.vstack([S, inner, V])


def fit_spheres(P):
    zs = np.linspace(*Z_RANGE, N_SPHERES)
    C = []
    for z in zs:
        m = np.abs(P[:, 2] - z) < 0.006
        C.append([0.0, (P[m, 1].min() + P[m, 1].max()) / 2, z])
    C = np.array(C)
    d = np.linalg.norm(P[:, None] - C[None], axis=2)
    a = d.argmin(1)
    r = np.array([d[a == i, i].max() for i in range(len(C))])
    while True:  # 덮음을 유지하는 한 가장 큰 구부터 1%씩 줄인다
        cand = []
        for i in range(len(C)):
            r2 = r.copy()
            r2[i] *= 0.99
            if (d <= r2[None]).any(1).all():
                cand.append((r[i], i))
        if not cand:
            break
        r[max(cand)[1]] *= 0.99
    r = np.ceil(r * 1000 - 1e-9) / 1000
    C = np.round(C, 4)
    d = np.linalg.norm(P[:, None] - C[None], axis=2)
    if not (d <= r[None]).any(1).all():
        raise RuntimeError("반올림 뒤 덮음 실패")
    return C, r


def block(link, C, r):
    lines = [f"    - {link}:"]
    for c, rr in zip(C, r):
        lines += [f'        - "center": [{c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f}]', f'          "radius": {rr:.3f}']
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--stl", required=True)
    ap.add_argument("--finger-open", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not 0.0 <= a.finger_open <= 0.04:
        raise SystemExit("손가락 관절값은 URDF 한계 0~0.04 m 안이어야 한다")
    T = read_stl(a.stl)
    P = sample_points(T)
    C, r = fit_spheres(P)
    src = Path(a.src).read_text()
    rules = re.findall(r"\{name: panda_finger_joint[12], rule: fixed, value: [0-9.]+\}", src)
    if len(rules) != 2 or "collision_spheres:" not in src or "panda_leftfinger" in src:
        raise SystemExit("원본 설정 파일 형식이 예상과 다르다")
    out = src
    for j in (1, 2):
        out = re.sub(rf"\{{name: panda_finger_joint{j}, rule: fixed, value: [0-9.]+\}}",
                     f"{{name: panda_finger_joint{j}, rule: fixed, value: {a.finger_open:.4f}}}", out)
    note = ("# [genai-replan2d R1] 원본에 없는 손가락 충돌 구를 덧붙이고(파일 끝), 손가락 관절 고정값을 Isaac 재생의\n"
            f"# 기본 손가락 위치 {a.finger_open:.4f} m로 바꿨다. 생성: sim/p3/make_finger_descriptor.py\n\n")
    Cr = C * np.array([-1.0, -1.0, 1.0])
    Cr[Cr == 0] = 0.0  # -0.0 표기 방지
    out = note + out.rstrip() + "\n" + block("panda_leftfinger", C, r) + "\n" + block("panda_rightfinger", Cr, r) + "\n"
    Path(a.out).write_text(out)
    V = T.reshape(-1, 3)
    info = dict(stl=str(a.stl), finger_open=a.finger_open, n_points=len(P), centers=C.tolist(), radii=r.tolist(),
                mesh_min=V.min(0).round(4).tolist(), mesh_max=V.max(0).round(4).tolist(),
                spheres_min=(C - r[:, None]).min(0).round(4).tolist(), spheres_max=(C + r[:, None]).max(0).round(4).tolist())
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
