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
from algos.p5_experiment import make_directory
from algos.experiment_scope import validate_protocol


class SingleRunTests(unittest.TestCase):
    def test_command_index_can_be_updated_atomically_more_than_once(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / 'commands.json'
            run_m1_s0.write_commands(path, [dict(name='train-m1')])
            run_m1_s0.write_commands(path, [dict(name='train-m1'), dict(name='evaluate-m1')])
            self.assertEqual(len(json.loads(path.read_text())), 2)
            self.assertEqual(list(Path(tmp).glob('.commands-*.tmp')), [])

    def exercise_complete_jobs(self, resume):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp)
            jobs = run_m1_s0.jobs_for(run, ('m1', 's0'), 11, 'cpu', run / 'tb')
            # Windows UNC can report EACCES for a missing deeply nested path;
            # create only its parents so job-existence checks stay meaningful.
            for job in jobs:
                make_directory(Path(job['output']).parent)
            plan = dict(protocol=dict(training_seeds=[11]),
                        scenarios={'test-nominal': dict(scenario_id='synthetic')})
            for job in (jobs[0], jobs[2]):
                directory = Path(job['output'])
                make_directory(directory)
                for episode in range(100):
                    for prefix in ('metrics', 'reward'):
                        (directory / ('%s-episode-%04d.json' % (prefix, episode))).write_text('{}')
                if not resume or job['variant'] == 's0':
                    # The fake worker creates its outputs only when called.
                    import shutil
                    shutil.rmtree(str(directory))

            def worker(argv, log):
                job = next(j for j in jobs if j['argv'] == argv)
                directory = Path(job['output'])
                make_directory(directory)
                if job['mode'] == 'train':
                    for episode in range(100):
                        for prefix in ('metrics', 'reward'):
                            (directory / ('%s-episode-%04d.json' % (prefix, episode))).write_text('{}')
                return 0

            def audited(directory, variant, mode, protocol, scene):
                return dict(actor_sha256=variant, metrics=dict(aql=1., awt=2., reference_cr_percent=0.))

            if resume:
                make_directory(Path(jobs[1]['output']))
                for job in jobs[:2]:
                    (run / (job['name'] + '.exitcode')).write_text('0\n')
                run_m1_s0.write_commands(run / 'commands.json', [dict(name='train-m1', exitcode=0)])
            with patch.object(run_m1_s0, 'verify_plan'), \
                    patch.object(run_m1_s0, 'run_logged', side_effect=worker) as logged, \
                    patch('summarize_experiments.audit_result', side_effect=audited), \
                    patch('export_test_curves.export'):
                run_m1_s0.execute(run, plan, jobs, resume=resume)
                self.assertEqual(logged.call_count, 2 if resume else 4)
                if resume:
                    self.assertTrue(all('--variant' in call.args[0] and
                        call.args[0][call.args[0].index('--variant') + 1] == 's0'
                        for call in logged.call_args_list))
            self.assertEqual(len(json.loads((run / 'commands.json').read_text())), 4)
            self.assertTrue(json.loads((run / 'summary.json').read_text())['completed'])

    def test_all_four_successful_jobs_update_commands_and_finish_summary(self):
        self.exercise_complete_jobs(resume=False)

    def test_resume_reuses_completed_m1_and_only_runs_s0(self):
        self.exercise_complete_jobs(resume=True)

    def test_continuation_records_runner_change_but_rejects_other_source_changes(self):
        import hashlib
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run = Path(tmp)
            plan = dict(source_sha256={'scripts/run_m1_s0.py': 'old-runner'})
            (run / 'plan.json').write_text(json.dumps(plan))
            with patch.object(run_m1_s0, 'verify_plan') as verify:
                updated, path = run_m1_s0.continuation_plan(run, plan)
                verify.assert_called_once_with(updated)
                self.assertEqual(plan['source_sha256']['scripts/run_m1_s0.py'], 'old-runner')
                self.assertEqual(updated['continuation']['original_plan_sha256'],
                                 hashlib.sha256((run / 'plan.json').read_bytes()).hexdigest())
                self.assertTrue(path.is_file())
            with patch.object(run_m1_s0, 'verify_plan', side_effect=ValueError('Frozen model source changed')):
                with self.assertRaisesRegex(ValueError, 'model source changed'):
                    run_m1_s0.continuation_plan(run, plan)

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
            bad = copy.deepcopy(plan)
            bad['source_sha256']['scripts/p5_worker.py'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'Frozen experiment input changed'):
                run_m1_s0.continuation_plan(run, bad)
            old_runner = copy.deepcopy(plan)
            old_runner['source_sha256']['scripts/run_m1_s0.py'] = 'old-runner'
            continued, _ = run_m1_s0.continuation_plan(run, old_runner)
            run_m1_s0.verify_plan(continued)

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
