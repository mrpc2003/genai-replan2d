"""v2 충돌 모델(손가락 구 포함)이 v1 Isaac 재생에서 손가락이 닿은 경로를 잡아내는지 확인한다(R1 사전 점검).

v1 test 경로(results/p3/*_paths.jsonl.gz)와 v1 기구학 재생 기록(replay_kin_*.json)을 읽어, 같은 장면 상자로
v2 공통 검사기를 다시 돌린다. 기구학 재생은 관절을 명령 자세에 바로 놓고 실제 충돌 메시 겹침을 쟀으므로
추종 오차가 없다. 기대: 손가락이 닿은 경로는 거의 모두 무효, 닿지 않은 경로는 대부분 유효로 남는다.
모델·test 결과를 새로 만드는 단계가 아니다(v1 산출물만 읽는다).

사용: P3_COLLISION=fingers python sim/p3/check_fingers_v1.py --v1 results/p3 --data <v1 data/p3> \
        --self-matrix <v2 self_matrix.json> --out <json>
"""
import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import env  # noqa: E402

FINGERS = ("panda_leftfinger", "panda_rightfinger")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--self-matrix", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if env.COLLISION != "fingers":
        raise SystemExit("P3_COLLISION=fingers로 실행한다")
    torch.set_num_threads(8)
    arm = env.Arm(a.self_matrix, device="cpu")
    out = {"collision": env.COLLISION, "desc": env.DESC, "fixed_joints": arm.fixed_joints,
           "n_spheres": int(len(arm.radii_np)), "splits": {}}
    for split in ("test", "ood_test"):
        d = np.load(Path(a.data) / f"{split}.npz", allow_pickle=False)
        idx = {str(s): i for i, s in enumerate(d["scene_id"])}
        paths = {}
        with gzip.open(Path(a.v1) / f"{split}_paths.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                paths[(r["cfg"], r["seed"], r["scene_id"])] = r["path"]
        kin = json.loads((Path(a.v1) / f"replay_kin_{split}.json").read_text())["records"]
        keys = [(r["cfg"], r["seed"], r["scene_id"]) for r in kin]
        # RRT 경로는 경유점 수가 제각각이라 길이별로 묶어 판정한다.
        valid = np.zeros(len(keys), dtype=bool)
        tags = np.zeros((len(keys), len(env.TAGS)), dtype=bool)
        by_len = {}
        for i, k in enumerate(keys):
            by_len.setdefault(len(paths[k]), []).append(i)
        for ii in by_len.values():
            W = np.stack([np.asarray(paths[keys[i]], dtype=float) for i in ii])
            B = np.stack([np.asarray(d["box"][idx[keys[i][2]]], dtype=float) for i in ii])
            v, t, _, _ = arm.check_paths(W, torch.as_tensor(B))
            valid[ii] = v.numpy()
            tags[ii] = t.numpy()
        finger = np.array([any(f in c for c in r["hit_colliders"] for f in FINGERS) for r in kin])
        contact = np.array([r["hit_steps"] > 0 for r in kin])
        other = contact & ~finger
        res = dict(n=len(kin), contact=int(contact.sum()), finger_contact=int(finger.sum()), other_contact=int(other.sum()),
                   finger_contact_flagged=float((~valid[finger]).mean()) if finger.any() else None,
                   other_contact_flagged=float((~valid[other]).mean()) if other.any() else None,
                   contact_free_still_valid=float(valid[~contact].mean()) if (~contact).any() else None,
                   tags_on_flagged=dict(Counter(env.TAGS[j] for i in np.where(~valid)[0]
                                                for j in np.where(tags[i])[0])),
                   by_cfg={})
        for c in sorted({k[0] for k in keys}):
            m = np.array([k[0] == c for k in keys])
            res["by_cfg"][c] = dict(n=int(m.sum()), contact=int((contact & m).sum()),
                                    contact_flagged=float((~valid[contact & m]).mean()) if (contact & m).any() else None,
                                    v2_valid=float(valid[m].mean()))
        out["splits"][split] = res
        print(split, json.dumps({k: v for k, v in res.items() if k != "by_cfg"}, ensure_ascii=False), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
