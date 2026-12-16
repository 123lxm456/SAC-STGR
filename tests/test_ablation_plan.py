"""Offline protocol, initialization and pairing checks. No SUMO or workers."""
import csv
import json
import runpy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_ablation import REFERENCE, execute, prepare
from run_fresh_experiments import METRICS, summarize
from run_m1_s0_paired import audit_training
from algos.experiment_scope import ABLATIONS, ablation_protocol, validate_protocol
from algos.ablation_models import worker_predictor
from algos.p5_models import create_p5_predictor


class AblationPlanTests(unittest.TestCase):
    def test_paired_jobs(self):
        reference = json.loads((REFERENCE / 'plan.json').read_text(encoding='utf-8'))
        m1 = [j for j in json.loads((REFERENCE / 'jobs.json').read_text(encoding='utf-8'))
              if j['variant'] == 'm1']
        with tempfile.TemporaryDirectory() as folder:
            for variant in ABLATIONS:
                run = Path(folder) / variant
                tb = Path(folder) / 'tb'
                plan, jobs = prepare(variant, run, tb)
                p = plan['protocol']
                self.assertEqual(p['online'], reference['protocol']['online'])
                self.assertEqual(p['evaluation'], reference['protocol']['evaluation'])
                self.assertEqual(len(jobs), 6)
                self.assertEqual([(j['mode'], j['seed']) for j in jobs],
                                 [(j['mode'], j['seed']) for j in m1])
                for train, test in zip(jobs[::2], jobs[1::2]):
                    self.assertEqual(train['variant'], variant)
                    self.assertEqual(test['variant'], variant)
                    self.assertEqual(test['argv'][-2:], ['--model-dir', train['output']])
                    self.assertEqual(train['seed'], test['seed'])
                with self.assertRaises(FileExistsError):
                    prepare(variant, run, tb)
                with patch('run_fresh_experiments.run_logged', return_value=1) as worker:
                    with self.assertRaises(RuntimeError):
                        execute(run, plan, jobs, 'all', tb)
                    worker.assert_called_once_with(jobs[0]['argv'], run / (jobs[0]['name'] + '.log'))
                with self.assertRaisesRegex(ValueError, 'successful training exit code'):
                    audit_training(jobs[1], p, plan['scenarios']['test-nominal']['scenario_id'])
                self.check_mock_summary(run, plan, jobs)
                p['online']['risk_lr'] *= 2
                with self.assertRaises(ValueError):
                    validate_protocol(p)

    def check_mock_summary(self, run, plan, jobs):
        protocol = plan['protocol']
        variant = protocol['experiments'][0]
        keys = (*METRICS, 'collision_pair_events', 'collision_events_per_1000_departed')
        fixtures = [dict(evaluation_seed=seed, metrics=dict.fromkeys(keys, i),
                         rewards=dict(reward_sum=i, reward_mean=i))
                    for i, seed in enumerate((11, 23, 37))]
        with patch('run_fresh_experiments.audit_result', side_effect=fixtures), \
                patch('run_fresh_experiments.audit_training', return_value={}):
            summarize(run, plan, jobs)
        summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['methods'][variant]['aql']['sample_std'], 1)
        with (run / 'test-per-seed.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        for row in [summary] + rows:
            for field in ('experiment_name', 'predictor_architecture'):
                self.assertEqual(row[field], protocol[field])

    def test_shared_initialization(self):
        for seed in (11, 23, 37):
            def model(variant):
                torch.manual_seed(seed)
                if variant == 'm1':
                    return create_p5_predictor(variant, 'original-v1')
                return worker_predictor(variant, ablation_protocol(variant))
            full = model('m1').state_dict()
            self.assertFalse(model('s0').state_dict())
            ab = model('a_b').state_dict()
            self.assertEqual(full.keys(), ab.keys())
            self.assertEqual([k for k in full if not torch.equal(full[k], ab[k])],
                             ['temporal_attention_bias'])
            self.assertEqual(ab['temporal_attention_bias'].abs().sum().item(), 0)

    def test_rwb_reference_and_padding(self):
        source = REFERENCE.parents[1] / 'references/SAC-RWB-main/algos/transformer_risk_model.py'
        original = runpy.run_path(str(source))['TransformerRiskPredictor']
        protocol = ablation_protocol('b0')
        self.assertEqual(protocol['experiment_name'], 'w/o spatial interaction')
        for seed in (11, 23, 37):
            torch.manual_seed(seed)
            ref = original(98, 1).eval()
            torch.manual_seed(seed)
            adapted = worker_predictor('b0', protocol).eval()
            self.assertEqual(adapted.network_config['architecture'], protocol['predictor_architecture'])
            ref_weights = ref.state_dict()
            self.assertEqual(ref_weights.keys(), adapted.state_dict().keys())
            self.assertTrue(all(torch.equal(v, ref_weights[k]) for k, v in adapted.state_dict().items()))
            restored = worker_predictor('b0', protocol).eval()
            restored.load_state_dict(adapted.state_dict(), strict=True)
            with torch.no_grad():
                states, actions = torch.rand(2, 10, 98), torch.rand(2, 10, 1) * 6 - 3
                mask = torch.ones(2, 10, dtype=torch.bool)
                self.assertTrue(torch.allclose(ref(states, actions / 3), restored(states, actions, mask),
                                               atol=1e-6))
                mask[:, :4] = False
                score = restored(states, actions, mask)
                states[:, :4], actions[:, :4] = 99, -99
                self.assertTrue(torch.allclose(score, restored(states, actions, mask), atol=1e-6))
