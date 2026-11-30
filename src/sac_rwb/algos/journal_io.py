"""Lossless streaming journals with transparent legacy JSONL compatibility."""
from contextlib import contextmanager
import gzip
import hashlib
import os
from pathlib import Path


def journal_path(path):
    path = Path(path)
    if str(path).endswith('.gz'):
        return path
    compressed = Path(str(path) + '.gz')
    plain_exists, compressed_exists = os.path.isfile(str(path)), os.path.isfile(str(compressed))
    if plain_exists and compressed_exists:
        raise ValueError('Ambiguous raw and compressed journals: ' + str(path))
    return path if plain_exists or not compressed_exists else compressed


@contextmanager
def open_journal(path, text=False):
    actual = journal_path(path)
    if str(actual).endswith('.gz'):
        stream = gzip.open(str(actual), 'rt' if text else 'rb', **({'encoding': 'utf-8'} if text else {}))
    else:
        stream = actual.open('r' if text else 'rb', **({'encoding': 'utf-8'} if text else {}))
    with stream:
        yield stream


def journal_digest_size(path):
    digest, size = hashlib.sha256(), 0
    with open_journal(path) as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


class JournalWriter:
    def __init__(self, path, compression=None):
        if compression not in (None, 'gzip'):
            raise ValueError('Unsupported journal compression: ' + str(compression))
        self.path = Path(str(path) + '.gz') if compression else Path(path)
        if os.path.isfile(str(path)) or os.path.isfile(str(Path(str(path) + '.gz'))):
            raise FileExistsError('Refusing to overwrite journal: ' + str(path))
        self.raw = self.path.open('xb')
        self.stream = (gzip.GzipFile(filename='', mode='wb', compresslevel=3, fileobj=self.raw, mtime=0)
                       if compression else self.raw)
        self.digest, self.size = hashlib.sha256(), 0

    def write(self, value):
        data = value.encode('utf-8')
        self.stream.write(data)
        self.digest.update(data)
        self.size += len(data)

    def flush(self):
        self.stream.flush()

    def close(self):
        try:
            self.stream.close()
        finally:
            self.raw.close()

    def metadata(self):
        return dict(file=self.path.name, logical_bytes=self.size,
                    logical_sha256=self.digest.hexdigest(), stored_bytes=self.path.stat().st_size)
