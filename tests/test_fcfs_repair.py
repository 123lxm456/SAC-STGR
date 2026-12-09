"""Recovery integrity checks with synthetic files; no traffic-performance evidence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src/sac_rwb'), str(ROOT / 'scripts')]
from experiment_plan import build_plan, verify_plan
from repair_fcfs_run import repair, BASELINE, OLD_BASELINE, SELF
from run_fresh_experiments import jobs_for


class FCFSRepairTests(unittest.TestCase):
    def setup_run(self, folder):
        run, tb = folder / 'run', folder / 'tb'
        run.mkdir(); tb.mkdir()
        protocol = json.loads((ROOT / 'plan/fresh_experiments.json').read_text())
        plan = build_plan(run, protocol)
        plan['source_sha256'][BASELINE] = OLD_BASELINE
        del plan['source_sha256'][SELF]
        (run / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
        jobs = jobs_for(run, protocol, 'cuda', tb)
        (run / 'jobs.json').write_text(json.dumps(jobs), encoding='utf-8')
        for job in jobs:
            if job['variant'] == 'fcfs' and job['seed'] == 11:
                output = Path(job['output']); output.mkdir(parents=True)
                (output / 'physical.jsonl.gz').write_bytes(b'synthetic failure evidence')
                (run / (job['name'] + '.exitcode')).write_text('1\n')
                (run / (job['name'] + '.log')).write_text('original failure traceback')
        return run, tb, plan, jobs

    def test_completed_v1_repair_and_second_failed_attempt_migrate_to_v2(self):
        from repair_fcfs_run import V1_BASELINE, V1_REPAIR, FIXED_BASELINE
        with tempfile.TemporaryDirectory() as name:
            run, tb, plan, jobs = self.setup_run(Path(name))
            plan['source_sha256'][BASELINE] = V1_BASELINE
            plan['source_sha256'][SELF] = V1_REPAIR
            (run / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
            old_archive = run / 'superseded-attempts/fcfs-movement-v1'
            old_archive.mkdir(parents=True)
            (old_archive / 'first.log').write_bytes(b'original movement error')
            old_audit = run / 'fcfs-movement-fix.json'
            old_audit.write_bytes(b'previous v1 audit')
            updated = repair(run, tb)
            verify_plan(updated)
            self.assertEqual(updated['source_sha256'][BASELINE], FIXED_BASELINE)
            self.assertEqual((old_archive / 'first.log').read_bytes(), b'original movement error')
            self.assertEqual(old_audit.read_bytes(), b'previous v1 audit')
            self.assertEqual(json.loads((run / 'plan-before-fcfs-movement-v2-fix.json').read_text()), plan)
            self.assertTrue((run / 'superseded-attempts/fcfs-movement-v2/'
                             'evaluate-fcfs-11/worker.log').is_file())
            repair(run, tb)

    def test_only_fcfs_attempts_and_old_summary_are_archived_models_preserved(self):
        with tempfile.TemporaryDirectory() as name:
            run, tb, old, jobs = self.setup_run(Path(name))
            original = (run / 'plan.json').read_bytes()
            protected = []
            for method in ('m1', 'ppo'):
                for phase in ('online', 'closed-loop'):
                    path = run / phase / method / '11' / 'keep'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes((method + phase).encode()); protected.append(path)
            before = [p.read_bytes() for p in protected]
            (run / 'summary.json').write_text('old mixed-version summary')
            # Even previously successful old FCFS tests must be recomputed.
            job = next(j for j in jobs if j['variant'] == 'fcfs' and j['seed'] == 23)
            Path(job['output']).mkdir(parents=True)
            (Path(job['output']) / 'result.json').write_text('old success')
            (run / (job['name'] + '.exitcode')).write_text('0\n')
            event = tb / run.name / 'test-fcfs-23'; event.mkdir(parents=True)
            (event / 'events').write_bytes(b'old TB')
            updated = repair(run, tb); verify_plan(updated)
            self.assertEqual(updated['protocol'], old['protocol'])
            self.assertEqual(updated['protocol_sha256'], old['protocol_sha256'])
            self.assertEqual((run / 'plan-before-fcfs-movement-v2-fix.json').read_bytes(), original)
            self.assertEqual([p.read_bytes() for p in protected], before)
            archive = run / 'superseded-attempts/fcfs-movement-v2'
            self.assertEqual((archive / 'evaluate-fcfs-11/worker.log').read_text(),
                             'original failure traceback')
            self.assertTrue((archive / 'evaluate-fcfs-23/tensorboard/events').is_file())
            self.assertFalse(event.exists()); self.assertFalse((run / 'summary.json').exists())
            for seed in (11, 23):
                self.assertFalse((run / ('evaluate-fcfs-' + str(seed) + '.exitcode')).exists())
            # A second repair must never retire the NEW successful test.
            Path(job['output']).mkdir(parents=True)
            (Path(job['output']) / 'result.json').write_text('new success')
            repair(run, tb)
            self.assertEqual((Path(job['output']) / 'result.json').read_text(), 'new success')

    def test_interrupted_archival_can_finish_without_losing_old_evidence(self):
        with tempfile.TemporaryDirectory() as name:
            run, tb, old, jobs = self.setup_run(Path(name))
            original_rename = Path.rename
            def interrupted(path, target):
                if path.name.endswith('.exitcode'):
                    raise OSError('synthetic power interruption')
                return original_rename(path, target)
            with patch.object(Path, 'rename', interrupted):
                with self.assertRaisesRegex(OSError, 'power interruption'):
                    repair(run, tb)
            self.assertEqual(json.loads((run / 'plan.json').read_text()), old)
            updated = repair(run, tb); verify_plan(updated)
            self.assertTrue((run / 'superseded-attempts/fcfs-movement-v2/'
                             'evaluate-fcfs-11/output/physical.jsonl.gz').is_file())

    def test_unrelated_source_change_rejected_before_any_archival(self):
        with tempfile.TemporaryDirectory() as name:
            run, tb, old, jobs = self.setup_run(Path(name))
            for key in (BASELINE, 'src/sac_rwb/sac/SAC.py'):
                bad = copy.deepcopy(old); bad['source_sha256'][key] = '0' * 64
                (run / 'plan.json').write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaises(ValueError):
                    repair(run, tb)
                self.assertFalse((run / 'fcfs-movement-v2-fix.json').exists())
                self.assertTrue((run / 'evaluate-fcfs-11.exitcode').is_file())

    def test_different_tensorboard_root_rejected_before_mutation(self):
        with tempfile.TemporaryDirectory() as name:
            run, tb, old, jobs = self.setup_run(Path(name))
            with self.assertRaisesRegex(ValueError, 'Frozen job paths'):
                repair(run, tb / 'wrong')
            self.assertFalse((run / 'fcfs-movement-v2-fix.json').exists())


if __name__ == '__main__':
    unittest.main()
