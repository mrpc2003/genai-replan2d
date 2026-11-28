"""Isaac Sim 렌더 그림: 장면의 벽, Franka, 방법별 손끝 궤적(작은 구)을 RTX로 렌더한다.

입력은 fig_candidates.py 결과. 장면마다 방법별 이미지 한 장(로봇은 선택 경로의 중간 자세).
사용: bash sim/isaac_python.sh sim/p3/isaac_figure.py --cands results/p3/fig_candidates.json --out results/p3/render
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--cands", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--methods", nargs="+", default=["ddpm-ddim8-K8", "twohead", "rrt"])
ap.add_argument("--res", nargs=2, type=int, default=[960, 720])
ap.add_argument("--eye", nargs=3, type=float, default=[1.25, -0.85, 1.05])
ap.add_argument("--target", nargs=3, type=float, default=[0.42, 0.0, 0.22])
ap.add_argument("--tag", default="")
ap.add_argument("--pose", choices=["start", "mid"], default="start", help="로봇을 그릴 자세(start: 시작 자세)")
ap.add_argument("--finger", type=float, default=0.04,
                help="그릴 손가락 관절값(m). v1 그림은 0.04, v2는 재생·충돌 모델과 같은 값(0)")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": args.res[0], "height": args.res[1]})

import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import FixedCuboid, VisualSphere  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from isaacsim.robot.manipulators.examples.franka import Franka  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, UsdLux  # noqa: E402

COL = {"over": np.array([0.10, 0.35, 0.95]), "near": np.array([0.05, 0.65, 0.25]),
       "other": np.array([0.55, 0.55, 0.55]), "invalid": np.array([0.90, 0.15, 0.15]),
       "rrt": np.array([0.55, 0.15, 0.75])}

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
franka = world.scene.add(Franka(prim_path="/World/Franka", name="franka"))
box = world.scene.add(FixedCuboid(prim_path="/World/Box", name="box", position=np.array([2.0, 2.0, 0.5]),
                                  scale=np.array([0.1, 0.1, 0.1]), color=np.array([0.62, 0.36, 0.22])))
cam = Camera(prim_path="/World/FigCam", resolution=tuple(args.res))
stage = omni.usd.get_context().get_stage()
dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
dome.CreateIntensityAttr(900.0)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(2500.0)
sun.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 35.0))
world.reset()
cam.initialize()
set_camera_view(eye=np.array(args.eye), target=np.array(args.target), camera_prim_path="/World/FigCam")
idx = None
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rows = json.loads(Path(args.cands).read_text())
made = []
for row in rows:
    x1, x2, y1, y2, h = row["box"]
    box.set_local_scale(np.array([x2 - x1, y2 - y1, h]))
    box.set_world_pose(position=np.array([(x1 + x2) / 2, (y1 + y2) / 2, h / 2]))
    for name in args.methods:
        m = row["methods"].get(name)
        if m is None:
            continue
        prims = []
        for ci, tr in enumerate(m["traces"]):
            if name == "rrt":
                col, rad = COL["rrt"], 0.008
            elif not m["cand_valid"][ci]:
                col, rad = COL["invalid"], 0.004
            else:
                col, rad = COL.get(m["cand_mode"][ci], COL["other"]), 0.007 if ci == m["selected"] else 0.005
            for pi, p in enumerate(tr[::max(1, len(tr) // 60)]):
                path = f"/World/Trace_{ci}_{pi}"
                world.scene.add(VisualSphere(prim_path=path, name=f"t{ci}_{pi}", position=np.array(p), radius=rad,
                                             color=col))
                prims.append((path, f"t{ci}_{pi}"))
        for nm, p, c in (("s", row["start_ee"], np.array([0.1, 0.1, 0.1])), ("g", row["goal_ee"], np.array([0.85, 0.75, 0.1]))):
            path = f"/World/End_{nm}"
            world.scene.add(VisualSphere(prim_path=path, name=f"end_{nm}", position=np.array(p), radius=0.018, color=c))
            prims.append((path, f"end_{nm}"))
        if args.pose == "mid" and m.get("selected") is not None:
            sel = m["paths"][m["selected"]]
            q_show = np.asarray(sel[len(sel) // 2], dtype=float)
        else:
            q_show = np.asarray(row["qs"], dtype=float)
        full = franka.get_joint_positions()
        full[:7] = q_show
        full[7:] = args.finger
        # 자세를 놓고 구동 목표도 같은 값으로 맞춘 뒤 물리 한 단계로 렌더 변환을 갱신한다. 다시 놓아 흔들림을 없앤다.
        franka.set_joint_positions(full)
        franka.apply_action(ArticulationAction(joint_positions=full))
        world.step(render=False)
        franka.set_joint_positions(full)
        for _ in range(40):
            world.render()
        drift = float(np.abs(franka.get_joint_positions()[:7] - q_show).max())
        rgba = cam.get_rgba()
        img = Path(out) / f"{row['scene_id']}_{name}{args.tag}.png"
        Image.fromarray(np.asarray(rgba)[..., :3].astype(np.uint8)).save(img)
        made.append((str(img), round(drift, 6)))
        for path, nm in prims:
            world.scene.remove_object(nm)
        world.render()
print("RENDERED", json.dumps(made), flush=True)
app.close()
