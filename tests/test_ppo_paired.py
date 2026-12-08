"""PPO paired scheduling, fairness and failure gates; no SUMO is started."""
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
import run_m1_s0_paired as paired
from algos.experiment_scope import validate_protocol
from algos.p5_experiment import make_directory

REFERENCE = ROOT / 'plan/p5/runs/m1-s0-300ep-20261203T090407826661977'


def profile():
    return paired.load_profile(ROOT / 'plan/p5/ppo_paired.json', 'ppo-paired-v1')


class PPOPairedTests(unittest.TestCase):
    def test_true_nonfinite_gradient_saves_diagnostics_and_does_not_step(self):
        import numpy as np
        import torch
        import original_worker
        from algos.system_baselines import PPOAgent, PPONumericalError
        model = PPOAgent(epochs=1, batch_size=2)
        state = np.zeros(98, dtype=np.float32)
        action = model.select_action([state])[0]
        model.record(state, action, 1., state, True, 'fixture')
        hook = model.log_std.register_hook(lambda grad: torch.full_like(grad, float('nan')))
        try:
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp, \
                    patch.object(model.optimizer, 'step') as step:
                with self.assertRaisesRegex(PPONumericalError, 'gradient elements'):
                    original_worker.update_ppo(model, Path(tmp), 77000, 23)
                step.assert_not_called()
                evidence = json.loads((Path(tmp) / 'ppo-failure.json').read_text())
                self.assertEqual(evidence['decision_steps'], 77000)
                self.assertEqual(evidence['seed'], 23)
                self.assertEqual(evidence['gradients']['log_std']['nonfinite_elements'], 1)
                self.assertTrue((Path(tmp) / 'ppo-failure.pth').is_file())
                snapshot = torch.load(str(Path(tmp) / 'ppo-failure.pth'), map_location='cpu')
                self.assertEqual(snapshot['batch']['states'].shape, (1, 98))
                self.assertIn('optimizer', snapshot)
                self.assertEqual(snapshot['context']['seed'], 23)
        finally:
            hook.remove()

    def test_profile_retains_historical_budgets_and_baseline_hyperparameters(self):
        p = profile()
        self.assertEqual(p['experiments'], ['ppo'])
        self.assertEqual(p['risk_variants'], [])
        baseline = json.loads((ROOT / 'plan/p5/protocol.json').read_text())['ppo']
        self.assertEqual({key: p['ppo'][key] for key in baseline}, baseline)
        self.assertEqual(p['ppo']['target_kl'], .01)
        old = json.loads((REFERENCE / 'plan.json').read_text())['protocol']
        for key in ('training_seeds', 'evaluation', 'reward_version', 'metric_schema', 'storage'):
            self.assertEqual(p[key], old[key])
        for key in ('decision_steps', 'episode_decisions', 'episodes'):
            self.assertEqual(p['online'][key], old['online'][key])

    def test_invalid_seed_budget_horizon_method_or_ppo_setting_rejected(self):
        for key in ('seed', 'test_seed', 'budget', 'horizon', 'method', 'ppo', 'storage', 'numerics'):
            p = profile()
            if key == 'seed':
                p['training_seeds'] = p['evaluation']['seeds'] = [1, 2, 3]
            elif key == 'test_seed':
                p['evaluation']['seeds'] = [3000, 3001, 3002]
            elif key == 'budget':
                p['online']['decision_steps'] = 100000
            elif key == 'horizon':
                p['evaluation']['simulation_steps'] = 3600
            elif key == 'method':
                p['experiments'].append('s0')
            elif key == 'ppo':
                p['ppo']['epochs'] = 20
            elif key == 'storage':
                p['storage']['journal_compression'] = None
            else:
                p.pop('ppo_numerics_version')
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_protocol(p)

    def test_six_jobs_pair_each_model_and_seed_without_cross_product(self):
        jobs = paired.jobs_for(Path('/synthetic/run'), profile(), 'cuda', Path('/synthetic/tb'))
        self.assertEqual(len(jobs), 6)
        self.assertEqual([j['seed'] for j in jobs], [11, 11, 23, 23, 37, 37])
        self.assertEqual({j['variant'] for j in jobs}, {'ppo'})
        for train, test in zip(jobs[::2], jobs[1::2]):
            self.assertEqual(test['argv'][test['argv'].index('--model-dir') + 1], train['output'])
            self.assertIn('--tensorboard-root', train['argv'])
        import run_experiments
        with self.assertRaisesRegex(ValueError, 'one-to-one'):
            run_experiments.jobs_for(Path('/synthetic/run'), profile())

    def test_reference_changes_fail_before_workers(self):
        plan = json.loads((REFERENCE / 'plan.json').read_text())
        plan['protocol'] = profile()
        plan['comparison_reference'] = paired.verify_comparison_reference(plan, REFERENCE)
        for key in ('input', 'scene', 'reward', 'receipt'):
            q = copy.deepcopy(plan)
            if key == 'input':
                q['input_sha256']['newroute1220_start0.xml'] = 'changed'
            elif key == 'scene':
                q['scenarios']['test-nominal']['scenario_id'] = 'changed'
            elif key == 'reward':
                q['protocol']['reward_version'] = 'physical-progress-v3'
            else:
                q['comparison_reference']['plan_sha256'] = 'changed'
            with self.subTest(key=key), self.assertRaises(ValueError):
                paired.verify_comparison_reference(q, REFERENCE)

    def test_failed_train_prevents_test_and_later_seeds(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp)
            jobs = paired.jobs_for(run, profile(), 'cpu', run / 'tb')
            make_directory(Path(jobs[0]['output']).parent)
            plan = dict(protocol=profile(), comparison_reference={'run_dir': str(REFERENCE)},
                        scenarios={'test-nominal': dict(scenario_id='synthetic')})
            with patch.object(paired, 'verify_plan'), patch.object(paired, 'verify_comparison_reference'), \
                    patch.object(paired, 'run_logged', return_value=1) as worker:
                with self.assertRaisesRegex(RuntimeError, 'test and subsequent jobs were not started'):
                    paired.execute(run, plan, jobs, 'all')
                self.assertEqual(worker.call_count, 1)
                self.assertEqual((run / 'train-ppo-11.exitcode').read_text().strip(), '1')
                self.assertFalse((run / 'evaluate-ppo-11.exitcode').exists())

    def test_successful_schedule_exports_three_seed_mean_and_sample_sd(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp)
            jobs = paired.jobs_for(run, profile(), 'cpu', run / 'tb')
            for job in jobs:
                make_directory(Path(job['output']).parent)
            plan = dict(protocol=profile(), protocol_sha256='synthetic',
                        comparison_reference={'run_dir': str(REFERENCE)},
                        scenarios={'test-nominal': dict(scenario_id='synthetic')})

            def training(job, protocol, scene):
                return dict(actor_sha256=str(job['seed']), risk_sha256=None)

            def audit(output, variant, mode, protocol, scene):
                job = next(j for j in jobs if Path(j['output']) == output)
                x = [11, 23, 37].index(job['seed']) + 1
                return dict(evaluation_seed=job['seed'], actor_sha256=str(job['seed']),
                            metrics=dict(aql=x, awt=2*x, reference_cr_percent=.1*x))

            def worker(argv, log):
                job = next(j for j in jobs if j['argv'] == argv)
                make_directory(Path(job['output']), new=True)
                if job['mode'] == 'evaluate':
                    (Path(job['output']) / 'test-curves.csv').write_text('synthetic')
                return 0

            with patch.object(paired, 'verify_plan'), patch.object(paired, 'verify_comparison_reference'), \
                    patch.object(paired, 'audit_training', side_effect=training), \
                    patch('summarize_experiments.audit_result', side_effect=audit), \
                    patch.object(paired, 'run_logged', side_effect=worker) as called:
                paired.execute(run, plan, jobs, 'all')
                self.assertEqual(called.call_count, 6)
                paired.execute(run, plan, jobs, 'test')
                self.assertEqual(called.call_count, 6)
                with self.assertRaisesRegex(ValueError, 'overwrite'):
                    paired.execute(run, plan, jobs, 'all')
            summary = json.loads((run / 'summary.json').read_text())
            self.assertEqual(set(summary['methods']), {'ppo'})
            self.assertEqual(len(summary['per_seed']), 3)
            self.assertEqual(summary['methods']['ppo']['aql']['mean'], 2)
            self.assertEqual(summary['methods']['ppo']['aql']['std'], 1)

    def test_prepare_only_freezes_matching_scenes_without_starting_workers(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp) / 'fresh'
            argv = ['run_ppo_paired.py', '--prepare-only', '--device', 'cpu', '--run-dir', str(run)]
            with patch.object(sys, 'argv', argv), patch.object(paired, 'execute') as execute:
                self.assertEqual(paired.main('ppo-paired-v1', 'ppo_paired.json'), 0)
                execute.assert_not_called()
            plan = json.loads((run / 'plan.json').read_text())
            paired.verify_plan(plan)
            paired.verify_comparison_reference(plan, REFERENCE)
            self.assertEqual(len(json.loads((run / 'jobs.json').read_text())), 6)

    def test_ppo_worker_preserves_compressed_evidence_tensorboard_and_frozen_test(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import original_worker
        from export_test_curves import export
        from summarize_experiments import audit_result
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from test_p5_worker import FakeEnv
        p = profile()
        # Tiny isolated fixture, not a research run and never passed to the CLI.
        p['online'].update(decision_steps=4, episode_decisions=2, episodes=2)
        p['evaluation']['simulation_steps'] = 6
        p['ppo'].update(rollout_decisions=2, epochs=1, batch_size=8)
        scene = dict(scenario_id='synthetic', route_hashes=['synthetic'], config='synthetic',
                     network='synthetic', density='nominal')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, \
                patch.object(original_worker, 'Env', FakeEnv), redirect_stdout(StringIO()):
            run = Path(tmp)
            model = run / 'online/ppo/11'
            tested = run / 'closed-loop/ppo/11/nominal/11'
            make_directory(model, new=True)
            make_directory(tested, new=True)
            original_worker.train_ppo(p, scene, 11, model, 'cpu', run / 'tb')
            trained = audit_result(model, 'ppo', 'train', p, 'synthetic')
            self.assertEqual(trained['effective_journal_storage']['physical'], 'gzip')
            self.assertTrue((model / 'rewards.jsonl.gz').is_file())
            self.assertEqual(len(list(model.glob('physical-episode-*.jsonl.gz'))), 2)
            self.assertFalse((model / 'online-data').exists())
            self.assertFalse((model / 'risk.pth').exists())
            events = EventAccumulator(trained['tensorboard_logdir']).Reload()
            tags = events.Tags()['scalars']
            for tag in ('episode/aql', 'episode/awt', 'episode/reference_cr_percent',
                        'reward/reward_sum', 'loss/ppo_policy', 'loss/ppo_value',
                        'training/ppo_gradient_norm_max'):
                self.assertIn(tag, tags)
            self.assertNotIn('episode/risk_loss_mean', tags)
            original_worker.evaluate_system(p, scene, 'ppo', 11, model, tested, 'cpu')
            result = audit_result(tested, 'ppo', 'evaluate', p, 'synthetic')
            self.assertEqual(result['evaluation_seed'], trained['seed'])
            self.assertEqual(result['actor_sha256'], trained['actor_sha256'])
            self.assertEqual(result['ppo_updates'], 0)
            export(tested, tested / 'test-curves.csv')
            self.assertEqual(len((tested / 'test-curves.csv').read_text().splitlines()), 7)


if __name__ == '__main__':
    unittest.main()
