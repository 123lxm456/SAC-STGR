"""LFS placeholders must never be mistaken for verified experiment data."""
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src/sac_rwb'), str(ROOT / 'scripts')]
from algos.journal_io import is_lfs_pointer, open_journal, unmaterialized_journals
from optimize_storage import optimize
from verify_storage import verify

POINTER = b'version https://git-lfs.github.com/spec/v1\noid sha256:' + b'a' * 64 + b'\nsize 123456\n'


class StorageVerificationTests(unittest.TestCase):
    def test_native_reader_explains_pointer_instead_of_gzip_error(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            path = Path(name) / 'rewards.jsonl.gz'
            path.write_bytes(POINTER)
            self.assertTrue(is_lfs_pointer(path))
            with self.assertRaisesRegex(ValueError, 'Git LFS pointer'):
                with open_journal(path) as stream:
                    stream.read()
            self.assertEqual(path.read_bytes(), POINTER)

    def test_preflight_lists_gzip_xz_weights_and_skips_real_data(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            root = Path(name)
            pointers = [root / p for p in ('rewards.jsonl.gz', 'events.jsonl.xz', 'actor.pth')]
            for path in pointers:
                path.write_bytes(POINTER)
            with gzip.open(root / 'physical.jsonl.gz', 'wb') as stream:
                stream.write(b'{}\n')
            self.assertEqual(unmaterialized_journals(root), sorted(pointers))
            self.assertFalse(is_lfs_pointer(root / 'physical.jsonl.gz'))
            self.assertFalse(is_lfs_pointer(root / 'missing.gz'))

    def test_verification_stops_before_digest_or_model_load(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            path = Path(name) / 'rewards.jsonl.gz'
            path.write_bytes(POINTER)
            with patch('verify_storage.journal_digest_size', side_effect=AssertionError('No bulk reads')), \
                    patch('verify_storage.torch.load', side_effect=AssertionError('No model loading')):
                with self.assertRaisesRegex(ValueError, 'not materialized'):
                    verify(name)
            self.assertEqual(path.read_bytes(), POINTER)

    def test_migration_reports_xz_pointer_as_unavailable_without_modification(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            root = Path(name)
            data = root / 'online-data'
            data.mkdir()
            (root / 'result.json').write_text('{"completed":true}')
            (data / 'storage.json').write_text(json.dumps(dict(events=dict(logical_bytes=123456))))
            pointer = data / 'events.jsonl.xz'
            pointer.write_bytes(POINTER)
            result = optimize(root, apply=True)
            self.assertEqual(result['unavailable'], [str(pointer)])
            self.assertEqual(result['saved_bytes'], 0)
            self.assertEqual(pointer.read_bytes(), POINTER)


if __name__ == '__main__':
    unittest.main()
