"""Bounded real-data benchmark; original sample data is never modified."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.journal_io import JournalWriter, open_journal, journal_digest_size


def benchmark(source, limit):
    with tempfile.TemporaryDirectory(prefix='storage-benchmark-', dir=str(ROOT / 'tmp')) as name:
        rows, size = [], 0
        with open_journal(source, text=True) as stream:
            for line in stream:
                rows.append(line)
                size += len(line.encode('utf-8'))
                if size >= limit:
                    break
        reports, expected = {}, None
        for codec in ('gzip', 'xz'):
            started = time.monotonic()
            writer = JournalWriter(Path(name) / (codec + '.jsonl'), codec)
            for row in rows:
                writer.write(row)
                writer.flush()  # Same write/flush pattern as HorizonRiskBuffer.
            writer.close()
            value = journal_digest_size(writer.path)
            if expected is not None and value != expected:
                raise ValueError('Lossless benchmark mismatch')
            expected = value
            reports[codec] = dict(stored_bytes=writer.path.stat().st_size,
                                  seconds=time.monotonic() - started)
        return dict(source=str(source), rows=len(rows), logical_bytes=size,
                    logical_sha256=expected[0], codecs=reports,
                    xz_vs_gzip_saving=1 - reports['xz']['stored_bytes'] / reports['gzip']['stored_bytes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--mib', type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.source, args.mib * 1024 * 1024), indent=2))
