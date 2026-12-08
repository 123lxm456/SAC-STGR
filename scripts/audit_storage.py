"""Read-only disk inventory including LFS pointers and replay/checkpoint bytes."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path


def audit(root):
    root = Path(root).resolve(strict=True)
    apparent, allocated, counts = Counter(), Counter(), Counter()
    largest, pointers = [], []
    for folder, directories, files in os.walk(root, followlinks=False):
        directories[:] = [d for d in directories if not (Path(folder) / d).is_symlink()]
        for name in files:
            path = Path(folder) / name
            if path.is_symlink():
                continue
            rel = path.relative_to(root).as_posix()
            stat = path.stat()
            if rel.startswith('.git/lfs/'):
                category = 'git_lfs_cache'
            elif rel.startswith('.git/'):
                category = 'git_other'
            elif 'replay-cache/' in rel or name.endswith('.mmap'):
                category = 'replay_cache'
            elif name.endswith(('.pth', '.pt')):
                category = 'weights'
            elif name.startswith('samples.jsonl'):
                category = 'risk_samples'
            elif name.startswith('events.jsonl'):
                category = 'risk_events'
            elif name.startswith('physical') and '.jsonl' in name:
                category = 'physical_journals'
            elif name.startswith('rewards.jsonl'):
                category = 'rewards'
            elif name.startswith('training.jsonl'):
                category = 'training_telemetry'
            elif 'tfevents' in name:
                category = 'tensorboard'
            elif name.endswith(('.xml', '.sumocfg')):
                category = 'scenario_or_sumo_xml'
            elif name == 'sumolog':
                category = 'sumo_log'
            else:
                category = 'other'
            apparent[category] += stat.st_size
            allocated[category] += getattr(stat, 'st_blocks', (stat.st_size + 511) // 512) * 512
            counts[category] += 1
            if 0 < stat.st_size < 1024 and not rel.startswith('.git/'):
                with path.open('rb') as stream:
                    data = stream.read()
                if data.startswith(b'version https://git-lfs.github.com/spec/v1'):
                    pointers.append(dict(path=rel, pointer=data.decode().splitlines()))
            largest.append((stat.st_size, rel))
            largest = sorted(largest, reverse=True)[:30]
    return dict(root=str(root), apparent_bytes=dict(apparent), allocated_bytes=dict(allocated),
                counts=dict(counts), total_bytes=sum(apparent.values()), largest=largest, lfs_pointers=pointers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2))
