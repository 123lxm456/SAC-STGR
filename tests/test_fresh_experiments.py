"""Synthetic functional checks, never traffic performance evidence."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import shutil
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src/sac_rwb'), str(ROOT/'scripts')]
from algos.experiment_scope import validate_protocol
from algos.joint_risk import JointRiskBuffer, prior_probability
from core.physical_reward import physical_reward
from sac.SAC import SAC_countinuous
from run_fresh_experiments import jobs_for


class FreshTests(unittest.TestCase):
    def test_python37_strict_temporary_directory_cleanup_regression(self):
        from run_fresh_experiments import write_test_tensorboard
        class StrictTemporaryDirectory:
            def __init__(self, **kwargs):
                self.name=tempfile.mkdtemp(**kwargs)
            def __enter__(self):return self.name
            def __exit__(self,*args):shutil.rmtree(self.name)
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            # Reproduce the Python 3.7 stdlib failure before testing the repair.
            with self.assertRaises(FileNotFoundError):
                with StrictTemporaryDirectory(dir=name) as pending:
                    Path(pending).rename(folder/'published')
            shutil.rmtree(str(folder/'published'))
            result=self._test_trajectory(folder)
            with patch('run_fresh_experiments.tempfile.TemporaryDirectory',StrictTemporaryDirectory):
                write_test_tensorboard(folder,folder/'tb',result,2)
            self.assertTrue((folder/'tb/complete.json').is_file())

    def _logging_repair_plan(self, folder):
        from algos.p5_experiment import make_directory
        from experiment_plan import build_plan
        from run_fresh_experiments import PY37_LOGGING_RUNNER_SHA256
        run=folder/'run';make_directory(run,new=True)
        protocol=json.loads((ROOT/'plan/fresh_experiments.json').read_text())
        plan=build_plan(run,protocol)
        plan['source_sha256']['scripts/run_fresh_experiments.py']=PY37_LOGGING_RUNNER_SHA256
        (run/'plan.json').write_text(json.dumps(plan),encoding='utf-8')
        return run,plan

    def test_logging_repair_preserves_protocol_models_and_original_plan(self):
        from run_fresh_experiments import repair_logging_manifest
        from experiment_plan import verify_plan
        with tempfile.TemporaryDirectory() as name:
            run,plan=self._logging_repair_plan(Path(name))
            original=(run/'plan.json').read_bytes()
            (run/'actor.pth').write_bytes(b'unchanged synthetic checkpoint')
            updated=repair_logging_manifest(run,plan)
            verify_plan(updated)
            self.assertEqual(updated['protocol_sha256'],plan['protocol_sha256'])
            self.assertEqual(updated['protocol'],plan['protocol'])
            expected=copy.deepcopy(plan)
            expected['source_sha256']['scripts/run_fresh_experiments.py']=hashlib.sha256((ROOT/'scripts/run_fresh_experiments.py').read_bytes()).hexdigest()
            self.assertEqual(updated,expected)
            self.assertEqual((run/'plan-before-py37-logging-fix.json').read_bytes(),original)
            self.assertEqual((run/'actor.pth').read_bytes(),b'unchanged synthetic checkpoint')
            before={p.name:p.read_bytes() for p in run.iterdir() if p.is_file()}
            self.assertEqual(repair_logging_manifest(run,updated),updated)
            self.assertEqual(before,{p.name:p.read_bytes() for p in run.iterdir() if p.is_file()})

    def test_logging_repair_rejects_unknown_revision_and_other_source_changes(self):
        from run_fresh_experiments import repair_logging_manifest
        with tempfile.TemporaryDirectory() as name:
            run,plan=self._logging_repair_plan(Path(name))
            original=(run/'plan.json').read_bytes()
            unknown=copy.deepcopy(plan)
            unknown['source_sha256']['scripts/run_fresh_experiments.py']='0'*64
            with self.assertRaisesRegex(ValueError,'known original runner'):
                repair_logging_manifest(run,unknown)
            plan['source_sha256']['src/sac_rwb/sac/SAC.py']='0'*64
            with self.assertRaisesRegex(ValueError,'Frozen experiment input changed'):
                repair_logging_manifest(run,plan)
            self.assertEqual((run/'plan.json').read_bytes(),original)
            self.assertFalse((run/'plan-before-py37-logging-fix.json').exists())

    def test_completed_training_and_test_are_audited_and_reused(self):
        import run_fresh_experiments as runner
        protocol=json.loads((ROOT/'plan/fresh_experiments.json').read_text())
        model=dict(actor_sha256='actor',risk_sha256='risk')
        tested=dict(model,evaluation_seed=11,physical_sha256='physical',metrics={},rewards={})
        with tempfile.TemporaryDirectory() as name:
            run=Path(name);jobs=[]
            for mode in ('train','evaluate'):
                job=dict(name=mode+'-m1-11',mode=mode,variant='m1',seed=11,output=str(run/mode))
                jobs.append(job);(run/(job['name']+'.exitcode')).write_text('0\n')
            plan=dict(protocol=protocol,scenarios={'test-nominal':{'scenario_id':'synthetic'}})
            with patch.object(runner,'verify_plan'),patch.object(runner,'audit_training',return_value=model), \
                 patch.object(runner,'audit_result',side_effect=lambda path,variant,mode,*args:model if mode=='train' else tested), \
                 patch.object(runner,'run_logged') as spawn,patch.object(runner,'write_test_tensorboard') as logging,patch.object(runner,'summarize'):
                runner.execute(run,plan,jobs,'all',run/'tb')
                spawn.assert_not_called()
                logging.assert_called_once()

    def _test_trajectory(self, output):
        from algos.p5_metrics import PhysicalMetrics
        from algos.journal_io import journal_digest_size
        rows = [dict(step=i, pairs=[], departed=['v'] if i==1 else [],
                     arrived=[], collided=[], vehicles=1, groups=1,
                     speed_sum=2., queue_sum=1., wait_sum=0.,
                     reference_conflicts=0, intersection_entries=1 if i==1 else 0)
                for i in (1,2)]
        (output/'physical.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
        measured = PhysicalMetrics()
        for row in rows:measured.add(row)
        return dict(physical_sha256=journal_digest_size(output/'physical.jsonl')[0],
                    metrics=measured.summary(),rewards=dict(reward_sum=-1.,reward_mean=-.5))

    def test_tensorboard_complete_curves_reused_without_duplicates(self):
        from run_fresh_experiments import write_test_tensorboard
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name);result=self._test_trajectory(folder);events=folder/'tb'
            write_test_tensorboard(folder,events,result,2)
            before=sorted(p.name for p in events.iterdir())
            write_test_tensorboard(folder,events,result,2)
            self.assertEqual(before,sorted(p.name for p in events.iterdir()))
            accumulator=EventAccumulator(str(events));accumulator.Reload()
            self.assertEqual(len(accumulator.Scalars('episode/mean_speed')),2)
            self.assertNotIn('episode/risk_loss_mean',accumulator.Tags()['scalars'])

    def test_tensorboard_interruption_leaves_no_final_directory_and_retries(self):
        from run_fresh_experiments import write_test_tensorboard
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name);result=self._test_trajectory(folder);events=folder/'tb'
            with patch('tensorboard_live.ScalarWriter') as writer:
                writer.return_value.flush.side_effect=OSError('synthetic write failure')
                with self.assertRaisesRegex(OSError,'synthetic write failure'):
                    write_test_tensorboard(folder,events,result,2)
            self.assertFalse(events.exists())
            self.assertEqual(list(folder.glob('tb.pending-*')),[])
            write_test_tensorboard(folder,events,result,2)
            self.assertTrue((events/'complete.json').is_file())

    def test_tensorboard_rejects_incomplete_directory_and_wrong_horizon(self):
        from run_fresh_experiments import write_test_tensorboard
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name);result=self._test_trajectory(folder);events=folder/'tb'
            with self.assertRaisesRegex(ValueError,'trajectory differs'):
                write_test_tensorboard(folder,events,result,3)
            self.assertFalse(events.exists())
            events.mkdir()
            with self.assertRaisesRegex(ValueError,'Incomplete or different'):
                write_test_tensorboard(folder,events,result,2)

    def test_budget_matrix_and_fcfs_no_training(self):
        p = json.loads((ROOT/'plan/fresh_experiments.json').read_text())
        validate_protocol(p)
        jobs = jobs_for(Path('/synthetic'), p, 'cpu', Path('/tb'))
        self.assertEqual(len(jobs),15)
        self.assertEqual(sum(j['mode']=='train' for j in jobs),6)
        self.assertFalse(any(j['variant']=='fcfs' and j['mode']=='train' for j in jobs))
        for j in jobs:
            if j['mode']=='evaluate':
                self.assertEqual(int(j['argv'][j['argv'].index('--seed')+1]),j['seed'])
        for field,value in [('reward_version','source-reward-v1'),('training_seeds',[11])]:
            bad=copy.deepcopy(p);bad[field]=value
            with self.assertRaises(ValueError):validate_protocol(bad)
        bad=copy.deepcopy(p);bad['online']['decision_steps']=300000
        with self.assertRaises(ValueError):validate_protocol(bad)

    def test_missing_training_stops_tests_before_simulation(self):
        import run_fresh_experiments as runner
        p=json.loads((ROOT/'plan/fresh_experiments.json').read_text())
        run=Path('/synthetic');jobs=jobs_for(run,p,'cpu',Path('/tb'))
        plan=dict(protocol=p,scenarios={'test-nominal':{'scenario_id':'synthetic'}})
        with patch.object(runner,'verify_plan'), patch.object(runner,'audit_training',side_effect=ValueError('missing model')), patch.object(runner,'run_logged') as spawn:
            with self.assertRaisesRegex(ValueError,'missing model'):runner.execute(run,plan,jobs,'test',Path('/tb'))
            spawn.assert_not_called()

    def test_prior_correction_and_no_braking_bonus(self):
        for prior in (.001,.05,.5):
            self.assertAlmostEqual(prior_probability(.5,prior),prior)
            self.assertGreater(prior_probability(.9,prior),prior_probability(.7,prior))
        self.assertLess(physical_reward(0,False,0),physical_reward(10,False,0))
        self.assertLess(physical_reward(10,True,0),physical_reward(0,False,0))

    def test_delayed_diagnostics_and_real_balanced_sampling(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            b=JointRiskBuffer(Path(tmp)/'samples',dict(split='train',scenario_id='synthetic',seed=11,run_id='unit'),sampling_seed=7)
            row=dict(state_seq=np.zeros((10,98)),action_seq=np.zeros((10,1)),valid_mask=np.ones(10,bool),score=.9,probability_estimate=.2,vehicle_id='v',episode=0)
            for i in range(8):b._write(row,1,'synthetic',i)
            for i in range(64):b._write(row,0,'synthetic',i)
            b._write(row,None,'censored',100)
            self.assertEqual(b.diagnostics()['resolved'],72)
            self.assertAlmostEqual(b.diagnostics()['brier'],(8*.8**2+64*.2**2)/72)
            self.assertEqual(float(b.sample(128)[-1].mean()),.5)
            b.close()

    def test_real_sac_update_budget_and_replay_cleanup(self):
        from sac.disk_replay import DiskReplayBuffer
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            with patch('sac.disk_replay.DiskReplayBuffer',side_effect=lambda sd,ad,cap,dvc,directory:DiskReplayBuffer(sd,ad,128,dvc,directory)):
                a=SAC_countinuous(state_dim=98,action_dim=1,net_width=16,dvc=torch.device('cpu'),gamma=.99,a_lr=3e-4,c_lr=3e-4,batch_size=16,alpha=.12,adaptive_alpha=True,replay_storage='memmap',replay_directory=Path(tmp)/'replay',updates_per_trigger=1,stable_updates=True)
            for i in range(64):a.replay_buffer.add(np.zeros(98,np.float32),np.zeros(1,np.float32),-float(i%11),np.zeros(98,np.float32),False)
            before=[p.detach().clone() for p in a.actor.parameters()]
            for _ in range(3):
                loss=a.train();self.assertEqual(loss['updates'],1)
                self.assertTrue(all(np.isfinite(v) for v in loss.values()))
            self.assertTrue(any(not torch.equal(x,y) for x,y in zip(before,a.actor.parameters())))
            self.assertFalse(a.alpha.requires_grad)
            a.replay_buffer.close();self.assertFalse((Path(tmp)/'replay').exists())

    def test_fresh_worker_with_synthetic_environment(self):
        from test_p5_worker import FakeEnv,FakeAgent
        from algos.p5_experiment import make_directory
        import p5_worker
        p=json.loads((ROOT/'plan/fresh_experiments.json').read_text())
        p['online'].update(decision_steps=40,episode_decisions=40,episodes=1,learning_starts=0)
        scene=dict(scenario_id='synthetic',route_hashes=['synthetic'],config='synthetic',network='synthetic')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            out=Path(tmp)/'run/online/m1/11';make_directory(out,new=True)
            with patch.object(p5_worker,'Env',FakeEnv),patch.object(p5_worker,'SAC_countinuous',FakeAgent):p5_worker.train(p,scene,'m1',11,out,'cpu')
            r=json.loads((out/'result.json').read_text())
            self.assertEqual(r['reward_version'],'physical-progress-v4')
            self.assertEqual(r['risk_updates'],0)
            self.assertGreater(r['risk_prequential']['resolved'],0)
            self.assertIn('prior_corrected',r['risk_reward_mapping'])
            self.assertTrue(all(json.loads(s)['risk_loss'] is None for s in (out/'training.jsonl').read_text().splitlines()))

    def test_actual_risk_gradient_and_rng_isolation(self):
        from algos.original_models import OriginalRiskPredictor
        from algos.risk_optimization import isolated_balanced_update
        m=OriginalRiskPredictor('m1')
        batch=(np.zeros((4,10,98),np.float32),np.zeros((4,10,1),np.float32),np.ones((4,10),bool),np.array([0,0,1,1],np.float32))
        rng=torch.random.get_rng_state().clone();before=m.classifier[0].weight.detach().clone()
        diagnostic=isolated_balanced_update(m,batch,'cpu',123)
        self.assertTrue(np.isfinite(diagnostic['loss']))
        self.assertFalse(torch.equal(before,m.classifier[0].weight))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
