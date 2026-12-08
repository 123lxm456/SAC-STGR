"""Original experiments: module isolation, scope enforcement and frozen execution."""
from contextlib import redirect_stderr, redirect_stdout
import copy
from io import StringIO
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
from algos.experiment_scope import validate_protocol, ALL_VARIANTS
from algos.p5_models import create_p5_predictor
from algos.p5_experiment import make_directory
from experiment_plan import build_plan, verify_plan
import run_experiments
import p5_worker
import original_worker
from test_p5_worker import FakeAgent, FakeEnv


def protocol():
    return json.loads((ROOT / 'plan/p5/protocol.json').read_text(encoding='utf-8'))


class OriginalScopeTests(unittest.TestCase):
    def test_a_b_changes_only_fixed_temporal_bias_and_b0_has_no_spatial_attention(self):
        torch.manual_seed(101)
        complete = create_p5_predictor('m1', 'original-v1').eval()
        torch.manual_seed(101)
        unbiased = create_p5_predictor('a_b', 'original-v1').eval()
        self.assertEqual(set(complete.state_dict()), set(unbiased.state_dict()))
        changed = [key for key, value in complete.state_dict().items()
                   if not torch.equal(value, unbiased.state_dict()[key])]
        self.assertEqual(changed, ['temporal_attention_bias'])
        self.assertAlmostEqual(float(complete.temporal_attention_bias[0, 0]), -1.8, places=6)
        self.assertEqual(float(unbiased.temporal_attention_bias.abs().sum()), 0)
        temporal = create_p5_predictor('b0', 'original-v1').eval()
        self.assertFalse(hasattr(temporal, 'spatial_encoder'))
        self.assertFalse(hasattr(temporal, 'readout_attention'))
        self.assertTrue(all('temporal_encoder' in name for name, module in temporal.named_modules()
                            if isinstance(module, torch.nn.MultiheadAttention)))
        self.assertTrue(hasattr(complete, 'ego_norm'))
        self.assertFalse(torch.equal(complete.temporal_encoder.layers[0].linear1.weight,
                                     complete.temporal_encoder.layers[1].linear1.weight))
        self.assertEqual({id(p) for g in temporal.optimizer.param_groups for p in g['params']},
                         {id(p) for p in temporal.parameters()})
        for model in (complete, unbiased, temporal):
            states = torch.rand(2, 10, 98)
            actions = torch.rand(2, 10, 1, requires_grad=True)
            mask = torch.ones(2, 10, dtype=torch.bool)
            mask[:, :4] = False
            score = model(states, actions, mask)
            changed_state = states.clone()
            changed_state[:, :4] = 999
            self.assertTrue(torch.allclose(score, model(changed_state, actions, mask), atol=1e-6))
            score.sum().backward()
            self.assertGreater(float(actions.grad[:, -1].abs().sum()), 0)

    def test_only_original_seven_are_accepted_and_extra_protocols_fail(self):
        current = validate_protocol(protocol())
        self.assertEqual(set(current['experiments']), {'m1', 'b0', 'a_b', 's0', 'ppo', 'fcfs', 'mixed'})
        for key, value in (('experiments', current['experiments'] + ['m2']),
                           ('offline', {'updates': 10}), ('version', 'main-v3')):
            changed = copy.deepcopy(current)
            changed[key] = value
            with self.assertRaises(ValueError):
                validate_protocol(changed)
        for name in ('m2', 'm3', 'a_fixed_bias'):
            with self.assertRaises(ValueError):
                create_p5_predictor(name, 'original-v1')

    def test_matrix_has_no_extra_method_density_or_fcfs_training(self):
        jobs = run_experiments.jobs_for(Path('/synthetic/run'), protocol())
        self.assertEqual({job['variant'] for job in jobs}, set(ALL_VARIANTS))
        self.assertEqual(sum(job['mode'] == 'train' for job in jobs), 18)
        self.assertEqual(sum(job['mode'] == 'evaluate' for job in jobs), 57)
        self.assertEqual(sum(job['variant'] == 'fcfs' for job in jobs), 3)
        self.assertTrue(all(job['mode'] == 'evaluate' for job in jobs if job['variant'] == 'fcfs'))
        self.assertTrue(all('offline' not in job['argv'] for job in jobs))

    def test_full_execution_missing_mixed_fails_before_creating_jobs(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            output = Path(tmp) / 'not-created'
            with patch.object(sys, 'argv', ['run_experiments.py', '--execute', '--output-root', str(output)]), \
                    redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    run_experiments.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse(output.exists())

    def test_plan_freezes_protocol_source_and_generated_test_scene(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            plan = build_plan(Path(tmp), protocol())
            verify_plan(plan)
            changed = copy.deepcopy(plan)
            changed['protocol']['online']['risk_lr'] = 1.0
            with self.assertRaisesRegex(ValueError, 'protocol changed'):
                verify_plan(changed)
            scene = Path(plan['scenarios']['test-nominal']['config'])
            scene.write_text(scene.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'input changed'):
                verify_plan(plan)

    def test_sac_ablations_train_and_s0_has_no_risk_collection_or_checkpoint(self):
        current = protocol()
        current['online'].update(decision_steps=60, episode_decisions=30, learning_starts=0)
        current['evaluation']['simulation_steps'] = 30
        scene = dict(scenario_id='synthetic', route_hashes=['synthetic'], config='synthetic',
                     network='synthetic', density='nominal')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, \
                patch.object(p5_worker, 'Env', FakeEnv), patch.object(p5_worker, 'SAC_countinuous', FakeAgent), \
                redirect_stdout(StringIO()):
            initial = set()
            for name in ('m1', 'b0', 'a_b', 's0'):
                output = Path(tmp) / 'online' / name / '11'
                make_directory(output, new=True)
                p5_worker.train(current, scene, name, 11, output, 'cpu')
                result = json.loads((output / 'result.json').read_text())
                self.assertEqual(result['protocol_version'], 'original-v1')
                self.assertEqual(result['decision_steps'], 60)
                self.assertEqual(result['sac_updates'], 15)
                initial.add(result['initial_actor_sha256'])
                if name == 's0':
                    self.assertFalse((output / 'risk.pth').exists())
                    self.assertFalse((output / 'online-data').exists())
                    self.assertIsNone(result['risk_sha256'])
                    self.assertEqual(result['inference']['calls'], 0)
                evaluation = Path(tmp) / 'evaluation' / name
                make_directory(evaluation, new=True)
                p5_worker.evaluate(current, scene, name, 3000, output, evaluation, 'cpu')
                self.assertEqual(json.loads((evaluation / 'result.json').read_text())['metrics']['simulation_steps'], 30)
            self.assertEqual(len(initial), 1)

    def test_ppo_real_updates_and_frozen_common_evaluation_without_risk_branch(self):
        current = protocol()
        current['online'].update(decision_steps=4, episode_decisions=2)
        current['ppo'].update(rollout_decisions=2, epochs=1, batch_size=8)
        current['evaluation']['simulation_steps'] = 6
        scene = dict(scenario_id='synthetic', route_hashes=['synthetic'], config='synthetic',
                     network='synthetic', density='nominal')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, patch.object(original_worker, 'Env', FakeEnv), \
                redirect_stdout(StringIO()):
            output = Path(tmp) / 'online/ppo/11'
            make_directory(output, new=True)
            original_worker.train_ppo(current, scene, 11, output, 'cpu')
            result = json.loads((output / 'result.json').read_text())
            self.assertTrue(result['completed'])
            self.assertGreater(result['ppo_updates'], 0)
            self.assertNotEqual(result['actor_sha256'], result['initial_actor_sha256'])
            self.assertFalse((output / 'risk.pth').exists())
            self.assertFalse((output / 'online-data').exists())
            evaluation = Path(tmp) / 'test'
            evaluation.mkdir()
            original_worker.evaluate_system(current, scene, 'ppo', 3000, output, evaluation, 'cpu')
            tested = json.loads((evaluation / 'result.json').read_text())
            self.assertEqual(tested['metrics']['simulation_steps'], 6)
            self.assertEqual(tested['actor_sha256'], result['actor_sha256'])
            (output / 'actor.pth').write_bytes(b'changed checkpoint')
            with self.assertRaisesRegex(ValueError, 'Frozen PPO checkpoint'):
                original_worker.evaluate_system(current, scene, 'ppo', 3000, output, Path(tmp) / 'unused', 'cpu')

    def test_historical_training_cannot_be_relabelled_as_original(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            output = Path(tmp)
            (output / 'result.json').write_text(json.dumps(dict(completed=True, variant='m1', protocol_version='main-v3')))
            with patch.object(p5_worker, 'Env') as env, self.assertRaisesRegex(ValueError, 'Historical weights'):
                p5_worker.evaluate(protocol(), {}, 'm1', 3000, output, output, 'cpu')
            env.assert_not_called()

    def test_fcfs_observes_reset_and_idle_steps_on_common_fixed_horizon(self):
        current = protocol()
        current['evaluation']['simulation_steps'] = 6
        scene = dict(scenario_id='synthetic', route_hashes=['synthetic'], config='synthetic',
                     network='synthetic', density='nominal')
        class Controller:
            def __init__(self):
                self.seen = []
            def observe(self, env, sim_res):
                self.seen.append(env.env_step)
            def actions(self, env, states):
                return {key: 0.0 for key in states}
        controller = Controller()
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, patch.object(original_worker, 'Env', FakeEnv), \
                patch.object(original_worker, 'FCFSController', return_value=controller):
            original_worker.evaluate_system(current, scene, 'fcfs', 3000, None, Path(tmp), 'cpu')
            self.assertEqual(controller.seen, list(range(1, 7)))
            result = json.loads((Path(tmp) / 'result.json').read_text())
            self.assertIsNone(result['actor_sha256'])
            self.assertEqual(result['metrics']['simulation_steps'], 6)

    def test_summary_cannot_accept_an_extra_method_or_a_prepared_only_plan(self):
        from summarize_experiments import summarize
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp)
            plan = build_plan(run, protocol())
            (run / 'plan.json').write_text(json.dumps(plan))
            jobs = run_experiments.jobs_for(run, plan['protocol'])
            (run / 'jobs.json').write_text(json.dumps(jobs + [dict(name='extra', output='extra')]))
            with self.assertRaisesRegex(ValueError, 'additional experiments'):
                summarize(run)
            (run / 'jobs.json').write_text(json.dumps(jobs))
            with self.assertRaises(FileNotFoundError):
                summarize(run)


if __name__ == '__main__':
    unittest.main()
