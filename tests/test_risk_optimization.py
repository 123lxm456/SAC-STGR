"""Functional synthetic checks; never evidence of traffic performance."""
import copy
import json
import random
from contextlib import redirect_stdout
from io import StringIO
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
from algos.risk_optimization import (RetainedRiskBuffer, centered_risk_signal,
                                     isolated_balanced_update)
from algos.experiment_scope import validate_protocol
from algos.p5_experiment import make_directory
from experiment_plan import protocol_hash
from test_p5_worker import FakeAgent, FakeEnv
import p5_worker


def profile():
    return json.loads((ROOT / 'plan/p5/m1_s0_optimized.json').read_text())


class RiskOptimizationTests(unittest.TestCase):
    def test_retains_real_positive_labels_after_recent_prior_becomes_zero(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            buffer = RetainedRiskBuffer(Path(tmp) / 'data', dict(split='train',
                scenario_id='synthetic', seed=1, run_id='synthetic'), max_size=64, sampling_seed=2)
            row = dict(state_seq=np.zeros((10, 98)), action_seq=np.zeros((10, 1)), valid_mask=[True]*10)
            for label in [1]*8 + [0]*64:
                buffer._write(row, label, 'synthetic', 10)
            self.assertEqual(buffer.prevalence, 0)
            self.assertEqual(buffer.sampling_status()['positive_pool'], 8)
            rng_before = random.getstate()
            batch = buffer.sample(128)
            self.assertEqual(random.getstate(), rng_before)
            self.assertEqual(float(batch[3].mean()), .5)
            self.assertEqual(batch[0].shape, (128, 10, 98))
            buffer.close()

    def test_insufficient_real_support_does_not_create_labels_or_fake_loss(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            buffer = RetainedRiskBuffer(Path(tmp) / 'data', dict(split='train',
                scenario_id='synthetic', seed=1, run_id='synthetic'))
            self.assertIsNone(buffer.sample(128)[0])
            self.assertEqual(buffer.sampling_status()['status'], 'insufficient_negatives')
            buffer.close()

    def test_neutral_balanced_classifier_zero_gradient_and_rng_isolation(self):
        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logit = torch.nn.Parameter(torch.tensor(0.0))
                self.optimizer = torch.optim.SGD(self.parameters(), lr=0)
            def forward(self, *args):
                torch.rand(5)  # Simulate random consumption by dropout.
                return self.logit.sigmoid().expand(4)
        model = Constant()
        batch = (np.zeros((4, 10, 98), np.float32), np.zeros((4, 10, 1), np.float32),
                 np.ones((4, 10), np.bool_), np.array([0, 1, 0, 1], np.float32))
        before = torch.get_rng_state().clone()
        metrics = isolated_balanced_update(model, batch, 'cpu', seed=23)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertAlmostEqual(float(model.logit.grad), 0., places=6)
        self.assertAlmostEqual(metrics['positive_loss'], np.log(2), places=6)
        self.assertAlmostEqual(metrics['negative_loss'], np.log(2), places=6)
        self.assertEqual(metrics['positive_score_mean'], .5)
        self.assertEqual(centered_risk_signal(.5), 0.)
        self.assertEqual(centered_risk_signal(0.), 0.)
        self.assertEqual(centered_risk_signal(1.), 1.)
        self.assertAlmostEqual(centered_risk_signal(.75), .5)
        with self.assertRaises(ValueError):
            centered_risk_signal(float('nan'))
        invalid = batch[:3] + (np.zeros(4, np.float32),)
        with self.assertRaisesRegex(ValueError, '50:50'):
            isolated_balanced_update(model, invalid, 'cpu', seed=23)

    def test_revision_hash_isolation_and_common_hyperparameters_unchanged(self):
        new = validate_protocol(profile())
        old = json.loads((ROOT / 'plan/p5/m1_s0_single.json').read_text())
        self.assertNotEqual(protocol_hash(new), protocol_hash(old))
        self.assertEqual(new['evaluation'], old['evaluation'])
        self.assertEqual(new['reward_version'], old['reward_version'])
        self.assertEqual(new['metric_schema'], old['metric_schema'])
        old_hp = dict(old['online']); old_hp.pop('risk_positive_prior_floor')
        self.assertEqual(new['online'], old_hp)
        changed = copy.deepcopy(new)
        changed['implementation_revision'] = old['implementation_revision']
        with self.assertRaisesRegex(ValueError, 'new implementation revision'):
            validate_protocol(changed)
        missing_schema = copy.deepcopy(new)
        missing_schema.pop('metric_schema')
        with self.assertRaisesRegex(ValueError, 'unchanged reference-cr-v1'):
            validate_protocol(missing_schema)

    def test_real_spatiotemporal_update_finite_reproducible_and_isolated(self):
        from algos.p5_models import create_p5_predictor
        model = create_p5_predictor('m1', 'original-v1')
        twin = create_p5_predictor('m1', 'original-v1')
        twin.load_state_dict(model.state_dict())
        batch = (np.ones((4, 10, 98), np.float32), np.zeros((4, 10, 1), np.float32),
                 np.ones((4, 10), np.bool_), np.array([0, 0, 1, 1], np.float32))
        initial = {key: value.clone() for key, value in model.state_dict().items()}
        before = torch.get_rng_state().clone()
        first = isolated_balanced_update(model, batch, 'cpu', seed=101)
        second = isolated_balanced_update(twin, batch, 'cpu', seed=101)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(first, second)
        self.assertTrue(all(torch.equal(value, twin.state_dict()[key]) for key, value in model.state_dict().items()))
        self.assertTrue(any(not torch.equal(value, initial[key]) for key, value in model.state_dict().items()))
        self.assertTrue(all(np.isfinite(value) for value in first.values()))

    def test_optimized_worker_logs_actual_epoch_skip_status_and_frozen_test(self):
        current = profile()
        current['online'].update(decision_steps=60, episode_decisions=30, learning_starts=0)
        current['evaluation']['simulation_steps'] = 30
        scene = dict(scenario_id='synthetic', route_hashes=['synthetic'],
                     config='synthetic', network='synthetic', density='nominal')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, \
                patch.object(p5_worker, 'Env', FakeEnv), \
                patch.object(p5_worker, 'SAC_countinuous', FakeAgent), redirect_stdout(StringIO()):
            initial = set()
            for variant in ('m1', 's0'):
                output = Path(tmp) / 'online' / variant / '11'
                make_directory(output, new=True)
                p5_worker.train(current, scene, variant, 11, output, 'cpu')
                result = json.loads((output / 'result.json').read_text())
                initial.add(result['initial_actor_sha256'])
                rows = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
                self.assertTrue(rows)
                self.assertTrue(all(row['epoch'] == 2 for row in rows))
                self.assertTrue(all(row['risk_loss'] is None for row in rows))
                if variant == 'm1':
                    self.assertTrue(all(row['risk_update_status']['status'] == 'insufficient_positives' for row in rows))
                else:
                    self.assertTrue(all(row['risk_update_status'] is None for row in rows))
                    self.assertFalse((output / 'online-data').exists())
                tested = Path(tmp) / ('test-' + variant)
                make_directory(tested, new=True)
                p5_worker.evaluate(current, scene, variant, 11, output, tested, 'cpu')
                evaluated = json.loads((tested / 'result.json').read_text())
                self.assertEqual(evaluated['inference']['calls'], 0)
                self.assertEqual(evaluated['sac_updates'], 0)
                self.assertEqual(evaluated['risk_updates'], 0)
                self.assertEqual(evaluated['implementation_revision'], 'risk-balanced-20261203')
                self.assertIn('reference_cr_percent', evaluated['metrics'])
            self.assertEqual(len(initial), 1)


if __name__ == '__main__':
    unittest.main()
