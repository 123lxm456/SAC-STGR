"""Lossless journal migration, failure recovery and native XZ compatibility."""
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
import tarfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src/sac_rwb')]
from algos.journal_io import JournalWriter, journal_digest_size, open_journal
from optimize_storage import archive_file, optimize, digest
from reward_logging import RewardRecorder
from core.output_storage import compressed_dump_options


class StorageArchiveTests(unittest.TestCase):
    def test_review_export_excludes_all_bulk_journal_encodings(self):
        from export_p5 import export
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            folder = Path(name)
            run = folder / 'run'
            run.mkdir()
            for base in ('samples.jsonl', 'events.jsonl'):
                for ext in ('', '.gz', '.xz'):
                    (run / (base + ext)).write_bytes(b'bulk data retained on server')
            (run / 'actor.pth').write_bytes(b'weights retained in review')
            destination = folder / 'review'
            export(run, destination)
            with tarfile.open(next(destination.glob('*.tar.gz'))) as stream:
                self.assertEqual(stream.getnames(), ['run/actor.pth'])
            self.assertEqual(len(list(run.iterdir())), 7)

    @unittest.skipUnless(shutil.which('sumo'), 'SUMO unavailable')
    def test_sumo_native_gzip_preserves_all_simulation_rows(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            folder = Path(name)
            cfg = ROOT / 'src/sac_rwb/real_data/osm.sumocfg'
            plain, zipped = folder / 'dump.xml', folder / 'dump.xml.gz'
            for target in (plain, zipped):
                subprocess.run(['sumo', '-c', str(cfg), '--end', '3', '--seed', '11',
                                '--netstate-dump', str(target), '--no-step-log', 'true'],
                               check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            old = ET.parse(plain).getroot()
            with gzip.open(zipped, 'rb') as stream:
                new = ET.parse(stream).getroot()
            self.assertGreater(len(old), 0)
            self.assertEqual([ET.tostring(row) for row in old], [ET.tostring(row) for row in new])

    def test_sumo_only_compresses_an_already_enabled_dump(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            cfg = Path(name) / 'scene.sumocfg'
            cfg.write_text('<configuration><output><netstate-dump value="rawdump.xml"/></output></configuration>')
            self.assertEqual(compressed_dump_options(cfg),
                             {'netstate-dump': str(cfg.parent / 'rawdump.xml.gz')})
            cfg.write_text('<configuration/>')
            self.assertEqual(compressed_dump_options(cfg), {})
            cfg.write_text('<configuration><output><netstate-dump value="rawdump.xml.gz"/></output></configuration>')
            self.assertEqual(compressed_dump_options(cfg), {})

    def test_xz_is_byte_exact_even_with_per_record_flush(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            path = Path(name) / 'samples.jsonl'
            content = ('{"value":0.12345678901234567,"mask":[true,false]}\r\n' * 500).encode()
            writer = JournalWriter(path, 'xz')
            for line in content.decode().splitlines(keepends=True):
                writer.write(line)
                writer.flush()
            writer.close()
            self.assertEqual(journal_digest_size(path), (hashlib.sha256(content).hexdigest(), len(content)))
            with open_journal(path) as stream:
                self.assertEqual(stream.read(), content)
            self.assertEqual(writer.metadata()['logical_bytes'], len(content))

    def test_rewards_compress_without_changing_summary_or_precision(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            plain = RewardRecorder(Path(name) / 'plain.jsonl')
            zipped = RewardRecorder(Path(name) / 'rewards.jsonl', compression='gzip')
            for step in range(10):
                for recorder in (plain, zipped):
                    recorder.record({'a': -1.2345678901234567, 'b': .02}, step + 1, 1)
            plain.close()
            zipped.close()
            self.assertEqual(plain.summary(), zipped.summary())
            self.assertEqual(digest(Path(name) / 'plain.jsonl'), digest(Path(name) / 'rewards.jsonl.gz'))

    def test_closed_job_migration_preserves_metadata_models_and_all_bytes(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            run = Path(name)
            job = run / 'online/m1/1'
            data = job / 'online-data'
            from algos.p5_experiment import make_directory
            make_directory(data, new=True)
            (job / 'result.json').write_text('{"completed":true}')
            (job / 'actor.pth').write_bytes(b'checkpoint untouched')
            raw = b'{"state":[0.12345678901234567,0,0],"mask":[true,false]}\n' * 5000
            (data / 'storage.json').write_text(json.dumps(dict(samples=dict(
                logical_bytes=len(raw), logical_sha256=hashlib.sha256(raw).hexdigest()))))
            with gzip.open(data / 'samples.jsonl.gz', 'wb') as stream:
                stream.write(raw)
            (job / 'rewards.jsonl').write_bytes(raw)
            before = {p: p.read_bytes() for p in (job / 'result.json', job / 'actor.pth', data / 'storage.json')}
            preview = optimize(run)
            self.assertEqual(len(preview['files']), 2)
            report = optimize(run, apply=True)
            self.assertGreater(report['saved_bytes'], 0)
            self.assertEqual(journal_digest_size(data / 'samples.jsonl'),
                             (hashlib.sha256(raw).hexdigest(), len(raw)))
            self.assertEqual(journal_digest_size(job / 'rewards.jsonl'),
                             (hashlib.sha256(raw).hexdigest(), len(raw)))
            self.assertTrue(all(p.read_bytes() == value for p, value in before.items()))
            self.assertEqual(optimize(run, apply=True)['files'], [])

    def test_unfinished_job_is_never_selected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            run = Path(name)
            (run / 'result.json').write_text('{"completed":false}')
            (run / 'rewards.jsonl').write_bytes(b'live data\n' * 100)
            self.assertEqual(optimize(run, apply=True)['completed_jobs'], 0)
            self.assertTrue((run / 'rewards.jsonl').exists())

    def test_conflict_retains_source_and_matching_duplicate_recovers(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            folder = Path(name)
            source = folder / 'rewards.jsonl'
            content = b'original\n' * 1000
            source.write_bytes(content)
            with gzip.open(str(source) + '.gz', 'wb') as stream:
                stream.write(b'conflict')
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                archive_file(source, 'gzip', folder / 'receipt.jsonl')
            self.assertEqual(source.read_bytes(), content)
            with gzip.open(str(source) + '.gz', 'wb') as stream:
                stream.write(content)
            archive_file(source, 'gzip', folder / 'receipt.jsonl')
            self.assertFalse(source.exists())
            self.assertEqual(digest(Path(str(source) + '.gz'))[1], len(content))

    def test_truncated_input_retained_and_no_partial_archive(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            folder = Path(name)
            source = folder / 'samples.jsonl.gz'
            with gzip.open(source, 'wb') as stream:
                stream.write(b'original\n' * 1000)
            source.write_bytes(source.read_bytes()[:-4])
            with self.assertRaises((EOFError, OSError)):
                archive_file(source, 'xz', folder / 'receipt.jsonl')
            self.assertTrue(source.exists())
            self.assertFalse((folder / 'samples.jsonl.xz').exists())
            self.assertFalse(list(folder.glob('.archive-*')))

    def test_original_metadata_mismatch_keeps_source(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            folder = Path(name)
            source = folder / 'samples.jsonl'
            source.write_bytes(b'valid but unexpected JSON data\n' * 100)
            with self.assertRaisesRegex(ValueError, 'original storage metadata'):
                archive_file(source, 'xz', folder / 'receipt.jsonl', ('0' * 64, 3000))
            self.assertTrue(source.exists())
            self.assertFalse((folder / 'samples.jsonl.xz').exists())

    def test_pointer_not_compressed_or_deleted(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as name:
            folder = Path(name)
            source = folder / 'rewards.jsonl'
            source.write_text('version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 999\n')
            (folder / 'result.json').write_text('{"completed":true}')
            self.assertEqual(optimize(folder, apply=True)['unavailable'], [str(source)])
            self.assertTrue(source.exists())


if __name__ == '__main__':
    unittest.main()
