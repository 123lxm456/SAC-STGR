"""Single-seed command construction and fail-fast dependency checks; no SUMO."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
import run_m1_s0
from algos.experiment_scope import validate_protocol


class SingleRunTests(unittest.TestCase):
    def test_profile_has_exact_requested_budget_and_one_common_seed(self):
        protocol = run_m1_s0.load_profile(ROOT / 'plan/p5/m1_s0_single.json', 11)
        self.assertEqual(protocol['experiments'], ['m1', 's0'])
        self.assertEqual(protocol['training_seeds'], [11])
        self.assertEqual(protocol['evaluation']['seeds'], [11])
        self.assertEqual(protocol['online']['episodes'], 100)
        self.assertEqual(protocol['online']['episode_decisions'], 1000)
        self.assertEqual(protocol['online']['decision_steps'], 100000)
        self.assertEqual(protocol['evaluation']['simulation_steps'], 1000)
        for change in ({'episode_decisions': 999}, {'episodes': 99}):
            bad = copy.deepcopy(protocol)
            bad['online'].update(change)
            with self.assertRaises(ValueError):
                validate_protocol(bad)
        formal = json.loads((ROOT / 'plan/p5/protocol.json').read_text())
        formal['training_seeds'] = [11]
        with self.assertRaises(ValueError):
            validate_protocol(formal)

    def test_jobs_train_then_load_their_own_model_and_log_tensorboard(self):
        run = Path('/synthetic/new-run')
        jobs = run_m1_s0.jobs_for(run, ('m1', 's0'), 11, 'cuda', Path('/synthetic/tensorboard'))
        self.assertEqual([j['name'] for j in jobs], ['train-m1', 'evaluate-m1', 'train-s0', 'evaluate-s0'])
        for train, test in ((jobs[0], jobs[1]), (jobs[2], jobs[3])):
            self.assertIn('--tensorboard-root', train['argv'])
            self.assertEqual(test['argv'][test['argv'].index('--model-dir') + 1], train['output'])
            self.assertEqual(test['argv'][test['argv'].index('--seed') + 1], '11')

    def test_prepare_only_freezes_valid_plan_without_starting_workers(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            with patch.object(sys, 'argv', ['run_m1_s0.py', '--variant', 'both', '--seed', '11',
                                          '--device', 'cpu', '--prepare-only', '--output-root', tmp]), \
                    patch.object(run_m1_s0, 'execute') as execute:
                self.assertEqual(run_m1_s0.main(), 0)
                execute.assert_not_called()
            run = next(Path(tmp).iterdir())
            plan = json.loads((run / 'plan.json').read_text())
            run_m1_s0.verify_plan(plan)
            jobs = json.loads((run / 'jobs.json').read_text())
            self.assertEqual(len(jobs), 4)
            self.assertEqual(plan['selected_variants'], ['m1', 's0'])
            self.assertNotEqual(plan['scenarios']['train']['scenario_id'],
                                plan['scenarios']['test-nominal']['scenario_id'])

    def test_failed_training_never_starts_its_test(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp)
            jobs = run_m1_s0.jobs_for(run, ('m1', 's0'), 11, 'cuda', run / 'tb')
            with patch.object(run_m1_s0, 'verify_plan'), \
                    patch.object(run_m1_s0, 'run_logged', return_value=1) as logged:
                with self.assertRaisesRegex(RuntimeError, 'dependent jobs were not started'):
                    run_m1_s0.execute(run, {}, jobs)
            self.assertEqual(logged.call_count, 1)
            self.assertFalse((run / 'evaluate-m1.exitcode').exists())


if __name__ == '__main__':
    unittest.main()
