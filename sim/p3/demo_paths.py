"""재생 검증기 점검용 경로 파일: val 시범 경로(양성 대조)와 시작→목표 직선(음성 대조)."""
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import env  # noqa: E402

data, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = np.load(data, allow_pickle=False)
with gzip.open(out, "wt") as f:
    for i in range(n):
        sid, qs, qg = str(d["scene_id"][i]), d["qs"][i], d["qg"][i]
        straight = np.linspace(qs, qg, env.H)
        f.write(json.dumps(dict(cfg="straight", seed=None, scene_id=sid, path=straight.tolist())) + "\n")
        for j, mode in enumerate(("over", "near")):
            if d["has"][i][j]:
                P = d["demo"][i][j]
                f.write(json.dumps(dict(cfg=f"demo_{mode}", seed=None, scene_id=sid, path=P.tolist())) + "\n")
print("wrote", out)
