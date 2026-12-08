"""Status distinguishes real progress, completed runs and failed runs."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from training_progress import TrainingProgress


class ProgressTests(unittest.TestCase):
    def test_ppo_update_counter_is_visible_in_console_and_status(self):
        console = StringIO()
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, redirect_stdout(console):
            with TrainingProgress(tmp, 1) as progress:
                progress.update(1, ppo_updates=7)
                progress.complete()
            self.assertIn('PPO_updates=7', console.getvalue())
            self.assertEqual(json.loads((Path(tmp) / 'progress.json').read_text())['ppo_updates'], 7)

    def test_initial_status_step_and_time_intervals_and_completion(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, redirect_stdout(StringIO()):
            output = Path(tmp)
            clock = [0.0]
            read = lambda: json.loads((output / 'progress.json').read_text(encoding='utf-8'))
            with TrainingProgress(output, 200, clock=lambda: clock[0]) as progress:
                self.assertEqual(read()['phase'], 'initializing')
                self.assertIsNone(read()['eta_seconds'])
                progress.update(1)
                progress.update(2)
                self.assertEqual(read()['decision_steps'], 1)
                clock[0] = 31
                progress.update(3)
                self.assertEqual(read()['decision_steps'], 3)
                progress.update(100)
                self.assertEqual(read()['percent'], 50)
                progress.stage('resetting', 'Waiting for controllable vehicle')
                self.assertEqual(read()['phase'], 'resetting')
                progress.update(200)
                progress.stage('saving', 'Saving models')
                self.assertNotEqual(read()['phase'], 'completed')
                progress.complete()
                self.assertEqual(read()['phase'], 'completed')
                self.assertEqual(read()['eta_seconds'], 0)
            self.assertFalse((output / 'progress.json.tmp').exists())

    def test_exception_is_recorded_without_hiding_original_failure(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'SUMO startup failed'):
                with TrainingProgress(tmp, 100) as progress:
                    progress.stage('starting_sumo', 'Starting SUMO')
                    raise RuntimeError('SUMO startup failed')
            row = json.loads((Path(tmp) / 'progress.json').read_text(encoding='utf-8'))
            self.assertEqual(row['phase'], 'failed')
            self.assertEqual(row['decision_steps'], 0)
            self.assertIn('SUMO startup failed', row['error'])

    def test_incomplete_or_regressing_steps_are_not_success(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, redirect_stdout(StringIO()):
            with self.assertRaises(RuntimeError):
                with TrainingProgress(tmp, 100) as progress:
                    progress.update(10)
                    with self.assertRaises(ValueError):
                        progress.update(9)
                    progress.complete()
            self.assertEqual(json.loads((Path(tmp) / 'progress.json').read_text())['phase'], 'failed')
