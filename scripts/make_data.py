"""지정 분할의 장면과 시범 JSONL을 생성한다."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replan2d import config
from replan2d.data import SPLIT_SPECS, build_split
from replan2d.io import write_jsonl, sha256_file


def main():
    """명령행 설정으로 분할과 매니페스트를 저장한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits', nargs='+', choices=SPLIT_SPECS, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'manifest.json'
    manifest = (json.loads(manifest_path.read_text(encoding='utf-8'))
                if manifest_path.exists() else {})
    try:
        revision = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = 'unknown'
    constants = {k: v for k, v in vars(config).items() if k.isupper()}
    for name in args.splits:
        scenes, demos, stats = build_split(name)
        directory = root / name
        scene_file, demo_file = directory / 'scenes.jsonl', directory / 'demos.jsonl'
        write_jsonl(scene_file, [s.to_dict() for s in scenes])
        write_jsonl(demo_file, [d.to_dict() for d in demos])
        manifest[name] = dict(sha256={'scenes.jsonl': sha256_file(scene_file),
                                     'demos.jsonl': sha256_file(demo_file)},
                              stats=stats, spec=SPLIT_SPECS[name], config=constants,
                              git_revision=revision)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                             encoding='utf-8')


if __name__ == '__main__':
    main()
