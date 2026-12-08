"""Paired schedule/statistics/failure tests; no simulator or training is run."""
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


def profile():
    return paired.load_profile(ROOT / 'plan/p5/m1_s0_paired.json')


class PairedTests(unittest.TestCase):
    def test_exact_budget_seed_matching_and_no_extra_methods(self):
        p = profile()
        self.assertEqual(p['training_seeds'], [11, 23, 37])
        self.assertEqual(p['training_seeds'], p['evaluation']['seeds'])
        self.assertEqual(p['online']['episodes'], 300)
        self.assertEqual(p['online']['decision_steps'], 300000)
        self.assertEqual(p['evaluation']['simulation_steps'], 1500)
        for mutation in ('duplicate', 'cross_product', 'budget', 'horizon', 'methods'):
            q = copy.deepcopy(p)
            if mutation == 'duplicate':
                q['training_seeds'] = q['evaluation']['seeds'] = [11, 11, 37]
            elif mutation == 'cross_product':
                q['evaluation']['seeds'] = [3000, 3001, 3002]
            elif mutation == 'budget':
                q['online']['decision_steps'] = 100000
            elif mutation == 'horizon':
                q['evaluation']['simulation_steps'] = 1000
            else:
                q['experiments'].append('b0')
            with self.assertRaises(ValueError):
                validate_protocol(q)

    def test_twelve_jobs_pair_own_model_seed_paths_and_tensorboard(self):
        jobs = paired.jobs_for(Path('/synthetic/run'), profile(), 'cuda', Path('/synthetic/tb'))
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({j['output'] for j in jobs}), 12)
        for train, test in zip(jobs[::2], jobs[1::2]):
            self.assertEqual((train['mode'], test['mode']), ('train', 'evaluate'))
            self.assertEqual(train['variant'], test['variant'])
            self.assertEqual(train['seed'], test['seed'])
            self.assertEqual(test['argv'][test['argv'].index('--model-dir')+1], train['output'])
            self.assertIn('--tensorboard-root', train['argv'])

    def test_generic_matrix_rejects_paired_profile(self):
        import run_experiments
        with self.assertRaisesRegex(ValueError,'one-to-one'):
            run_experiments.jobs_for(Path('/synthetic/run'),profile())

    def test_standalone_test_rejects_failed_training_exit_before_reading_model(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run=Path(tmp);jobs=paired.jobs_for(run,profile(),'cpu',run/'tb')
            make_directory(Path(jobs[0]['model_dir']))
            (run/'train-m1-11.exitcode').write_text('1\n')
            with patch('summarize_experiments.audit_result') as audit:
                with self.assertRaisesRegex(ValueError,'successful training exit code'):
                    paired.audit_training(jobs[1],profile(),'synthetic')
                audit.assert_not_called()

    def test_failed_training_stops_before_dependent_test(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp)
            p = profile()
            jobs = paired.jobs_for(run, p, 'cpu', run / 'tb')
            make_directory(Path(jobs[0]['output']).parent)
            plan = dict(protocol=p, scenarios={'test-nominal':dict(scenario_id='synthetic')})
            with patch.object(paired, 'verify_plan'), patch.object(paired, 'run_logged', return_value=1) as worker:
                with self.assertRaisesRegex(RuntimeError, 'test and subsequent jobs were not started'):
                    paired.execute(run, plan, jobs, 'all')
                self.assertEqual(worker.call_count, 1)
                self.assertIn('train', worker.call_args.args[0])

    def test_all_six_trainings_and_tests_and_three_seed_sample_sd(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp); p = profile()
            jobs = paired.jobs_for(run, p, 'cpu', run / 'tb')
            for j in jobs:
                make_directory(Path(j['output']).parent)
            plan = dict(protocol=p, protocol_sha256='synthetic',
                        scenarios={'test-nominal':dict(scenario_id='synthetic')})
            def training(job, protocol, scene):
                return dict(seed=job['seed'], actor_sha256=job['variant']+str(job['seed']), risk_sha256=None)
            def audit(output, variant, mode, protocol, scene):
                job = next(j for j in jobs if Path(j['output']) == output)
                x = [11,23,37].index(job['seed'])+1
                return dict(evaluation_seed=job['seed'], actor_sha256=variant+str(job['seed']),
                    risk_sha256=None, metrics=dict(simulation_steps=1500,aql=x,awt=2*x,reference_cr_percent=.1*x))
            def worker(argv, log):
                job=next(j for j in jobs if j['argv']==argv)
                make_directory(Path(job['output']))
                if job['mode']=='evaluate':
                    (Path(job['output'])/'test-curves.csv').write_text('synthetic fixture')
                return 0
            with patch.object(paired,'verify_plan'), patch.object(paired,'audit_training',side_effect=training), \
                    patch('summarize_experiments.audit_result',side_effect=audit), \
                    patch.object(paired,'run_logged',side_effect=worker) as called:
                paired.execute(run,plan,jobs,'all')
                self.assertEqual(called.call_count,12)
                # Standalone test re-audits all models/results without rerunning.
                paired.execute(run,plan,jobs,'test')
                self.assertEqual(called.call_count,12)
            summary=json.loads((run/'summary.json').read_text())
            self.assertEqual(len(summary['per_seed']),6)
            self.assertEqual(summary['methods']['m1']['aql']['mean'],2)
            self.assertEqual(summary['methods']['m1']['aql']['std'],1)
            self.assertTrue((run/'test-summary.csv').exists())

    def test_prepare_only_builds_frozen_twelve_job_plan_without_workers(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run=Path(tmp)/'fresh'
            with patch.object(sys,'argv',['run_m1_s0_paired.py','--prepare-only','--device','cpu','--run-dir',str(run)]), \
                    patch.object(paired,'execute') as execute:
                self.assertEqual(paired.main(),0)
                execute.assert_not_called()
            plan=json.loads((run/'plan.json').read_text())
            paired.verify_plan(plan)
            self.assertNotEqual(plan['scenarios']['train']['scenario_id'],plan['scenarios']['test-nominal']['scenario_id'])
            self.assertEqual(len(json.loads((run/'jobs.json').read_text())),12)


if __name__=='__main__':
    unittest.main()
