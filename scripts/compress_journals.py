"""Verify and losslessly compress bulk journals from a closed experiment.

Default is inspection only. --apply replaces each raw journal only after a
full gzip round trip and byte-level SHA-256 verification; models are untouched.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path, compressed=False):
    value, size = hashlib.sha256(), 0
    opener = gzip.open if compressed else open
    with opener(str(path), 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
            size += len(block)
    return value.hexdigest(), size


def compress_run(directory, apply=False):
    run = Path(directory).resolve(strict=True)
    protected = (ROOT / 'references').resolve()
    if run == protected or protected in run.parents:
        raise ValueError('references is strictly read-only')
    done = (run / 'exitcode').is_file() or ((run / 'manifest.json').is_file() and (run / 'counts.json').is_file())
    if (run / 'result.json').is_file():
        done = done or json.loads((run / 'result.json').read_text(encoding='utf-8')).get('completed') is True
    if not done:
        raise ValueError('No completion/closure evidence. Never compress a running experiment.')
    files = sorted(p for p in run.rglob('*.jsonl') if p.name in ('samples.jsonl', 'events.jsonl')
                   or p.name.startswith('physical'))
    for path in files:
        path.resolve().relative_to(run)
        if path.is_symlink():
            raise ValueError('Refusing linked journal: ' + str(path))
    report = dict(run=str(run), applied=apply, files=[], logical_bytes=0, stored_bytes=0)
    if not apply:
        report['files'] = [p.relative_to(run).as_posix() for p in files]
        report['logical_bytes'] = sum(p.stat().st_size for p in files)
        return report
    lock = run / '.journal-compression.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        for source in files:
            before = source.stat()
            with source.open('rb') as stream:
                if stream.read(64).startswith(b'version https://git-lfs.github.com/spec/v1'):
                    raise ValueError('LFS pointer without data; fetch LFS content first: ' + str(source))
            original_hash, original_size = digest(source)
            destination = Path(str(source) + '.gz')
            temporary = None
            try:
                if not destination.exists():
                    fd, name = tempfile.mkstemp(prefix=source.name + '-', suffix='.tmp', dir=str(source.parent))
                    os.close(fd)
                    temporary = Path(name)
                    with source.open('rb') as stream, temporary.open('wb') as raw_target:
                        with gzip.GzipFile(filename='', mode='wb', compresslevel=3, fileobj=raw_target, mtime=0) as target:
                            written = 0
                            for block in iter(lambda: stream.read(1024 * 1024), b''):
                                target.write(block)
                                written += len(block)
                                if written % (64 * 1024 * 1024) == 0:
                                    print('Compressing {}: {} MiB'.format(source.name, written // (1024 * 1024)),
                                          file=sys.stderr, flush=True)
                    if digest(temporary, compressed=True) != (original_hash, original_size):
                        raise ValueError('Compression round-trip mismatch: ' + str(source))
                    temporary.replace(destination)
                    temporary = None
                if digest(destination, compressed=True) != (original_hash, original_size):
                    raise ValueError('Existing gzip differs from raw journal: ' + str(source))
                after = source.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError('Journal changed during compression; raw retained: ' + str(source))
                entry = dict(raw=source.relative_to(run).as_posix(), gzip=destination.relative_to(run).as_posix(),
                             logical_sha256=original_hash, logical_bytes=original_size,
                             stored_sha256=digest(destination)[0], stored_bytes=destination.stat().st_size)
                # Append and flush the verification receipt before removing only
                # this verified source. A crash leaving both copies is recoverable
                # by rerunning --apply; it never silently chooses one copy.
                with (run / 'journal-compression.jsonl').open('a', encoding='utf-8') as receipt:
                    receipt.write(json.dumps(entry) + '\n')
                    receipt.flush()
                source.unlink()
                print('Verified {} -> {} bytes: {}'.format(original_size, entry['stored_bytes'], source.name),
                      file=sys.stderr, flush=True)
                report['files'].append(entry)
                report['logical_bytes'] += original_size
                report['stored_bytes'] += entry['stored_bytes']
            finally:
                if temporary is not None and temporary.is_file():
                    temporary.unlink()
    finally:
        lock.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print(json.dumps(compress_run(args.run_dir, args.apply), indent=2))


if __name__ == '__main__':
    main()
