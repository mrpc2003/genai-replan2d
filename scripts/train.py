"""명령행 학습 진입점."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replan2d.data import DemoSet, load_split
from replan2d.train import TrainConfig, train


def main():
    """분할과 학습 설정을 읽고 모델을 학습한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', choices=('ddpm', 'single', 'twohead'), required=True)
    parser.add_argument('--train', required=True)
    parser.add_argument('--val')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--updates', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--T', type=int, default=64)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--ckpt-every', type=int, default=500)
    parser.add_argument('--ema-decay', type=float, default=0.0)
    parser.add_argument('--threads', type=int, help='CPU 스레드 수(여러 실행을 동시에 돌릴 때 경합 방지)')
    parser.add_argument('--scene-limit', type=int)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    dataset = DemoSet(*load_split(args.train))
    if args.scene_limit is not None:
        dataset = dataset.subset(range(min(args.scene_limit, len(dataset.scenes))))
    val = DemoSet(*load_split(args.val)) if args.val else None
    config = TrainConfig(args.kind, args.seed, args.updates, args.batch_size, args.lr,
                         args.weight_decay, args.T, args.log_every, args.ckpt_every,
                         args.ema_decay)
    train(config, dataset, args.out, args.device, val)


if __name__ == '__main__':
    main()
