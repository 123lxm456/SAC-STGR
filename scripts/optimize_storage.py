"""Audit or losslessly archive completed jobs; never prune models or evidence.

Only samples/events and rewards are eligible. Original result/storage manifests
stay unchanged; an append-only receipt records physical representation changes.
"""
import argparse
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.journal_io import is_lfs_pointer
BLOCK = 1024 * 1024


def sync_directory(path):
    if hasattr(os, 'O_DIRECTORY'):
        fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def open_exact(path):
    opener = lzma.open if path.suffix == '.xz' else gzip.open if path.suffix == '.gz' else open
    return opener(path, 'rb')


def digest(path):
    value, size = hashlib.sha256(), 0
    with open_exact(path) as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            value.update(block)
            size += len(block)
    return value.hexdigest(), size


def archive_file(source, codec, receipt, expected_payload=None):
    """Bounded memory; verify full decompression before removing exact source."""
    before = source.stat()
    with source.open('rb') as stream:
        if stream.read(64).startswith(b'version https://git-lfs.github.com/spec/v1'):
            raise ValueError('LFS pointer is not experiment data: ' + str(source))
    base = str(source)[:-3] if source.suffix == '.gz' else str(source)
    target = Path(base + ('.xz' if codec == 'xz' else '.gz'))
    if target.is_symlink():
        raise ValueError('Refusing linked destination: ' + str(target))
    fd, name = tempfile.mkstemp(prefix='.archive-', suffix='.tmp', dir=str(source.parent))
    temp = Path(name)
    original, size = hashlib.sha256(), 0
    try:
        with os.fdopen(fd, 'wb') as raw:
            if codec == 'xz':
                output = lzma.LZMAFile(raw, 'w', filters=[dict(
                    id=lzma.FILTER_LZMA2, preset=1, dict_size=8 * BLOCK)])
            else:
                output = gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=6, mtime=0)
            with open_exact(source) as stream, output:
                for block in iter(lambda: stream.read(BLOCK), b''):
                    original.update(block)
                    size += len(block)
                    output.write(block)
            raw.flush()
            os.fsync(raw.fileno())
        expected = (original.hexdigest(), size)
        if expected_payload is not None and expected != expected_payload:
            raise ValueError('Source differs from original storage metadata; original retained: ' + str(source))
        opener = lzma.open if codec == 'xz' else gzip.open
        check, checked = hashlib.sha256(), 0
        with opener(temp, 'rb') as stream:
            for block in iter(lambda: stream.read(BLOCK), b''):
                check.update(block)
                checked += len(block)
        if (check.hexdigest(), checked) != expected:
            raise ValueError('Archive round-trip mismatch')
        if target.exists():
            if digest(target) != expected:
                raise ValueError('Conflicting archive; original retained: ' + str(target))
        elif temp.stat().st_size < before.st_size:
            os.replace(temp, target)
            sync_directory(target.parent)
        else:
            return dict(source=str(source), saved_bytes=0, retained='compression did not reduce size')
        after = source.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError('Source changed; both copies retained: ' + str(source))
        entry = dict(source=str(source), archive=str(target), codec=codec,
                     logical_sha256=expected[0], logical_bytes=size,
                     before_bytes=before.st_size, after_bytes=target.stat().st_size,
                     saved_bytes=before.st_size - target.stat().st_size)
        with receipt.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(entry) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(receipt.parent)
        source.unlink()
        sync_directory(source.parent)
        return entry
    finally:
        if temp.exists():
            temp.unlink()


def optimize(run, apply=False):
    supplied = Path(run)
    if supplied.is_symlink():
        raise ValueError('Refusing linked run')
    run = supplied.resolve(strict=True)
    if run == ROOT or run == ROOT / 'references' or ROOT / 'references' in run.parents:
        raise ValueError('Specify an experiment directory, never project root/references')
    jobs, candidates, unavailable = [], [], []
    manifests = sorted(run.rglob('result.json'))
    for manifest in manifests:
        manifest.resolve().relative_to(run)
        result = json.loads(manifest.read_text(encoding='utf-8'))
        if result.get('completed') is not True:
            continue
        job = manifest.parent
        jobs.append(str(job))
        paths = [(job / 'rewards.jsonl', 'gzip')]
        for name in ('samples', 'events'):
            base = job / 'online-data' / (name + '.jsonl')
            paths.extend([(base, 'xz'), (Path(str(base) + '.gz'), 'xz')])
        for source, codec in paths:
            # Windows UNC may report access denied for absent optional parents.
            if not os.path.isfile(str(source)):
                continue
            source.resolve().relative_to(run)
            if source.is_symlink() or any(p.is_symlink() for p in source.parents if p != run.parent):
                raise ValueError('Refusing linked artifact: ' + str(source))
            if source.is_file():
                with source.open('rb') as stream:
                    pointer = stream.read(64).startswith(b'version https://git-lfs.github.com/spec/v1')
                if pointer:
                    unavailable.append(str(source))
                else:
                    candidates.append((source, codec))
        storage = job / 'online-data/storage.json'
        if os.path.isfile(str(storage)):
            metadata = json.loads(storage.read_text(encoding='utf-8'))
            for name in ('samples', 'events'):
                base = job / 'online-data' / (name + '.jsonl')
                if name in metadata:
                    present = [Path(str(base) + ext) for ext in ('', '.gz', '.xz')
                               if Path(str(base) + ext).is_file()]
                    if not present:
                        unavailable.append(str(base))
                    unavailable.extend(str(p) for p in present if is_lfs_pointer(p))
    report = dict(run=str(run), applied=apply, completed_jobs=len(jobs), unavailable=sorted(set(unavailable)),
                  candidate_bytes=sum(p.stat().st_size for p, _ in candidates), files=[], saved_bytes=0)
    if not apply:
        report['files'] = [dict(source=str(p), codec=c) for p, c in candidates]
        return report
    lock = run / '.storage-optimization.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    try:
        for source, codec in candidates:
            metadata_path = source.parent / 'storage.json'
            expected = None
            if source.parent.name == 'online-data' and metadata_path.is_file():
                metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
                record = metadata.get(source.name.split('.')[0])
                if record:
                    expected = (record['logical_sha256'], record['logical_bytes'])
            entry = archive_file(source, codec, run / 'storage-archive.jsonl', expected)
            report['files'].append(entry)
            report['saved_bytes'] += entry['saved_bytes']
            print(json.dumps(entry), file=sys.stderr, flush=True)
    finally:
        lock.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print(json.dumps(optimize(args.run_dir, args.apply), indent=2))


if __name__ == '__main__':
    main()
