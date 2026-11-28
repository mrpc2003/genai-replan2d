"""로봇 팔 첫 실행(손가락 없음)과 수정 후 실행의 val·test·OOD test 장면이 얼마나 같은지 센다.

두 실행 모두 같은 생성 규칙과 분할별 난수 시드(sim/p3/make_data.py SPLIT_SEEDS)로 장면을 만들었다. 충돌 모델이
바뀌면 시작·목표 자세가 무효가 되는 장면이 달라져 일부 장면이 바뀐다. 장면 = (시작 관절값, 목표 관절값, 벽)이
소수 6자리까지 같으면 같은 장면으로 본다. 입력 파일은 동결 계획의 SHA-256과 대조한다.
사용: python scripts/p3_scene_overlap.py <첫 실행 data 폴더> <수정 후 data 폴더> results/p3v2/scene_overlap.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
old, new, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
plans = {"old": json.loads((ROOT / "results/p3/frozen_plan.json").read_text()),
         "new": json.loads((ROOT / "results/p3v2/frozen_plan.json").read_text())}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def keys(p):
    # 이 과제가 만든 데이터 파일이고 열기 전에 동결 계획의 SHA-256과 대조했다(scene_id가 object 배열이라 pickle 허용).
    d = np.load(p, allow_pickle=True)
    return [tuple(np.round(np.concatenate([d["qs"][i], d["qg"][i], d["box"][i]]), 6)) for i in range(len(d["scene_id"]))]


res = {}
for split in ("val", "test", "ood_test"):
    po, pn = old / f"{split}.npz", new / f"{split}.npz"
    for tag, p in (("old", po), ("new", pn)):
        want = plans[tag].get("data_sha256", {}).get(split)
        assert want is None or want == sha(p), (tag, split)
    ko, kn = keys(po), keys(pn)
    res[split] = dict(n_old=len(ko), n_new=len(kn), shared=len(set(ko) & set(kn)),
                      sha_old=sha(po), sha_new=sha(pn))
out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: (v["shared"], v["n_new"]) for k, v in res.items()}))
