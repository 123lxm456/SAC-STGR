"""Storage changes preserve replay sampling, labels, metrics and original bytes."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
sys.path.insert(0, str(ROOT / 'scripts'))
from sac.SAC import ReplayBuffer, SAC_countinuous
from sac.disk_replay import DiskReplayBuffer
from algos.horizon_risk import HorizonRiskBuffer
from algos.p4_data import read_dataset, sha_file
from algos.p5_experiment import corpus_fingerprint
from algos.journal_io import JournalWriter, journal_digest_size, journal_path
from compress_journals import compress_run


class EfficientStorageTests(unittest.TestCase):
    def test_binary_hash_streams_and_logical_jsonl_hash_survives_compression(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp)/'large.bin'
            payload = b'x'*(2*1024*1024+127)
            path.write_bytes(payload)
            with patch.object(Path, 'read_bytes', side_effect=AssertionError('Whole-file reads forbidden')):
                self.assertEqual(sha_file(path), hashlib.sha256(payload).hexdigest())
            journal = Path(tmp)/'samples.jsonl'
            journal.write_bytes(b'{"value": 1}\n')
            expected = sha_file(journal)
            with gzip.open(str(journal)+'.gz', 'wb') as stream:
                stream.write(journal.read_bytes())
            journal.unlink()
            self.assertEqual(sha_file(journal), expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_replay_indices_and_values_match_original(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            old = ReplayBuffer(3, 1, 8, 'cuda')
            new = DiskReplayBuffer(3, 1, 8, 'cuda', Path(tmp)/'cache')
            for i in range(8):
                sample = (np.array([i, .1, .2], np.float32), np.array([.3], np.float32),
                          .1, np.array([.2, .3, .4], np.float32), i%2 == 0)
                old.add(*sample)
                new.add(*sample)
            torch.cuda.manual_seed_all(19)
            expected = old.sample(32)
            state = torch.cuda.get_rng_state()
            torch.cuda.manual_seed_all(19)
            actual = new.sample(32)
            self.assertTrue(torch.equal(state, torch.cuda.get_rng_state()))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, actual)))
            new.close()

    def test_replay_wraparound_exact_samples_rng_and_owned_cleanup(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            old = ReplayBuffer(3, 1, 8, 'cpu')
            new = DiskReplayBuffer(3, 1, 8, 'cpu', Path(tmp) / 'cache')
            for i in range(12):
                args = (np.array([i, i+.1, -i], np.float32), np.array([.3], np.float32),
                        i/3, np.array([i+1, 0, 0], np.float32), i%2 == 0)
                old.add(*args)
                new.add(*args)
            self.assertEqual((old.ptr, old.size), (new.ptr, new.size))
            torch.manual_seed(19)
            expected = old.sample(32)
            state = torch.get_rng_state()
            torch.manual_seed(19)
            actual = new.sample(32)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, actual)))
            new.close()
            self.assertFalse((Path(tmp) / 'cache').exists())

    def test_five_sac_updates_match_device_replay_exactly(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            options = dict(state_dim=3, action_dim=1, net_width=16, dvc=torch.device('cpu'),
                           gamma=.99, a_lr=3e-4, c_lr=3e-4, batch_size=8, alpha=.12, adaptive_alpha=True)
            torch.manual_seed(7)
            with patch('sac.SAC.ReplayBuffer', side_effect=lambda sd, ad, max_size, dvc: ReplayBuffer(sd, ad, 32, dvc)):
                old = SAC_countinuous(**options)
            torch.manual_seed(7)
            with patch('sac.disk_replay.DiskReplayBuffer', side_effect=lambda sd, ad, size, dvc, directory:
                       DiskReplayBuffer(sd, ad, 32, dvc, directory)):
                new = SAC_countinuous(**dict(options, replay_storage='memmap', replay_directory=Path(tmp)/'cache'))
            for i in range(32):
                sample = (np.array([i/32, .1, .2], np.float32), np.array([.3], np.float32),
                          .1, np.array([.2, .3, .4], np.float32), False)
                old.replay_buffer.add(*sample)
                new.replay_buffer.add(*sample)
            torch.manual_seed(99)
            expected = old.train()
            torch.manual_seed(99)
            actual = new.train()
            self.assertEqual(expected, actual)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(old.actor.parameters(), new.actor.parameters())))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(old.q_critic.parameters(), new.q_critic.parameters())))
            new.replay_buffer.close()

    def test_compressed_and_raw_risk_datasets_have_identical_labels_bytes_fingerprints(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            directories = []
            for name, compression in (('raw', None), ('gzip', 'gzip'), ('xz', 'xz')):
                folder = Path(tmp)/name
                buffer = HorizonRiskBuffer(folder, dict(split='train', scenario_id='synthetic', seed=1,
                                                        run_id='identical'), compression=compression)
                buffer.start_episode(0)
                buffer.set_vehicle_route('v', ['synthetic'])
                for step in range(20):
                    buffer.add('v', np.zeros(98, np.float32), np.array([.2], np.float32), context=('v','j'), step=step)
                    self.assertIsInstance(buffer.staged['v']['state_seq'], np.ndarray)
                    buffer.record_scores({'v': .2})
                    buffer.confirm_action('v', float(np.float32(.2)), step)
                    buffer.observe(step+1, ['v'] if step == 8 else [], [], ['v'])
                buffer.close()
                directories.append(folder)
            self.assertEqual(read_dataset(directories[0]), read_dataset(directories[1]))
            self.assertEqual(read_dataset(directories[0]), read_dataset(directories[2]))
            self.assertEqual(corpus_fingerprint([directories[0]]), corpus_fingerprint([directories[1]]))
            self.assertEqual(corpus_fingerprint([directories[0]]), corpus_fingerprint([directories[2]]))
            self.assertEqual(journal_digest_size(directories[0]/'samples.jsonl'), journal_digest_size(directories[1]/'samples.jsonl'))
            self.assertLess(journal_path(directories[1]/'samples.jsonl').stat().st_size,
                            (directories[0]/'samples.jsonl').stat().st_size)
            metadata = directories[1]/'storage.json'
            value = json.loads(metadata.read_text())
            value['samples']['logical_sha256'] = '0'*64
            metadata.write_text(json.dumps(value), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'lossless storage metadata'):
                read_dataset(directories[1])

    def test_finished_run_compression_preserves_bytes_models_and_training_monitor(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp)
            (run/'exitcode').write_text('0\n')
            raw = (b'{"state":[0,0,0],"label":0}\r\n' * 100)
            (run/'samples.jsonl').write_bytes(raw)
            (run/'actor.pth').write_bytes(b'synthetic model')
            (run/'training.jsonl').write_bytes(b'live monitor retained\n')
            self.assertEqual(compress_run(run)['files'], ['samples.jsonl'])
            result = compress_run(run, apply=True)
            self.assertEqual(len(result['files']), 1)
            self.assertFalse((run/'samples.jsonl').exists())
            with gzip.open(str(run/'samples.jsonl.gz'), 'rb') as stream:
                self.assertEqual(stream.read(), raw)
            self.assertEqual((run/'actor.pth').read_bytes(), b'synthetic model')
            self.assertEqual((run/'training.jsonl').read_bytes(), b'live monitor retained\n')

    def test_unfinished_run_and_conflicting_gzip_are_rejected_without_deleting_raw(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp)
            (run/'samples.jsonl').write_bytes(b'original\n')
            with self.assertRaises(ValueError):
                compress_run(run, apply=True)
            (run/'exitcode').write_text('0\n')
            with gzip.open(str(run/'samples.jsonl.gz'), 'wb') as stream:
                stream.write(b'wrong\n')
            with self.assertRaises(ValueError):
                compress_run(run, apply=True)
            self.assertEqual((run/'samples.jsonl').read_bytes(), b'original\n')

    def test_native_compressed_reader_checks_footer_on_early_close(self):
        from p5_storage import open_journal
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            path = root/'samples.jsonl.gz'
            with gzip.open(str(path), 'wb') as stream:
                stream.write(b'complete data\n' * 100)
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaises((EOFError, OSError)):
                with open_journal(root/'samples.jsonl', root) as stream:
                    stream.read(1)
