"""체크포인트의 후보를 생성하고 공통 검사기로 평가한다."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replan2d.data import load_split
from replan2d.diffusion import cosine_schedule
from replan2d.evaluate import generate_candidates, judge_scene, summarize
from replan2d.train import load_checkpoint


def main():
    """체크포인트와 분할을 읽고 후보 판정 결과를 저장한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--sampler', choices=('ddpm', 'ddim'), default='ddpm')
    parser.add_argument('--S', type=int, default=64)
    parser.add_argument('--K', type=int, required=True)
    parser.add_argument('--eval-seed', type=int, default=0)
    parser.add_argument('--repeat', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', required=True)
    parser.add_argument('--save-paths', action='store_true')
    args = parser.parse_args()
    model, checkpoint = load_checkpoint(args.ckpt, args.device)
    scenes, _ = load_split(args.data)
    paths = generate_candidates(checkpoint['config']['kind'], model, scenes, args.K,
                                sampler=args.sampler, S=args.S,
                                sched=cosine_schedule(checkpoint['config']['T']),
                                eval_seed=args.eval_seed, repeat=args.repeat, device=args.device)
    results = [judge_scene(s, p) for s, p in zip(scenes, paths)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {'args': vars(args), 'summary': summarize(results), 'scenes': results}
    out.write_text(json.dumps(payload,
                              ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if args.save_paths:
        np.save(out.with_suffix('.npy'), paths)


if __name__ == '__main__':
    main()
