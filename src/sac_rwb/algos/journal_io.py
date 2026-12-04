"""Lossless streaming journals with transparent legacy JSONL compatibility."""
from contextlib import contextmanager
import gzip
import hashlib
import lzma
import os
from pathlib import Path


def is_lfs_pointer(path):
    """Recognize an unmaterialized Git LFS file without reading bulk data."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 1024:
        return False
    with path.open('rb') as stream:
        return stream.read(64).startswith(b'version https://git-lfs.github.com/spec/v1')


def unmaterialized_journals(directory):
    """List pointer stubs before a long validation pass, without downloading."""
    return [p for p in sorted(Path(directory).rglob('*'))
            if p.suffix in ('.gz', '.xz', '.jsonl', '.pth', '.pt') and is_lfs_pointer(p)]


def journal_path(path):
    path = Path(path)
    if str(path).endswith(('.gz', '.xz')):
        return path
    candidates = [p for p in (path, Path(str(path) + '.gz'), Path(str(path) + '.xz'))
                  if os.path.isfile(str(p))]
    if len(candidates) > 1:
        raise ValueError('Ambiguous raw and compressed journals: ' + str(path))
    return candidates[0] if candidates else path


@contextmanager
def open_journal(path, text=False):
    actual = journal_path(path)
    if is_lfs_pointer(actual):
        raise ValueError('Git LFS pointer is not materialized experiment data: {}. '
                         'Run git lfs pull for this experiment before reading it.'.format(actual))
    if str(actual).endswith(('.gz', '.xz')):
        opener = lzma.open if str(actual).endswith('.xz') else gzip.open
        stream = opener(str(actual), 'rt' if text else 'rb', **({'encoding': 'utf-8'} if text else {}))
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
        if compression not in (None, 'gzip', 'xz'):
            raise ValueError('Unsupported journal compression: ' + str(compression))
        suffix = {'gzip': '.gz', 'xz': '.xz', None: ''}[compression]
        self.path = Path(str(path) + suffix)
        if any(os.path.isfile(str(path) + ext) for ext in ('', '.gz', '.xz')):
            raise FileExistsError('Refusing to overwrite journal: ' + str(path))
        self.raw = self.path.open('xb')
        if compression == 'xz':
            # Fast LZMA with an 8 MiB dictionary captures overlapping H10 windows
            # across vehicles. This changes bytes on disk only, never JSON data.
            self.stream = lzma.LZMAFile(self.raw, 'w', filters=[dict(
                id=lzma.FILTER_LZMA2, preset=1, dict_size=8 * 1024 * 1024)])
        elif compression:
            self.stream = gzip.GzipFile(filename='', mode='wb', compresslevel=3, fileobj=self.raw, mtime=0)
        else:
            self.stream = self.raw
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
