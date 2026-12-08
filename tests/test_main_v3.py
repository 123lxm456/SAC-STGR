"""Correctness checks for M1; synthetic data cannot establish traffic gains."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.main_risk import (MainRiskPredictor, NaturalWindowBuffer,
                             prior_weighted_update, risk_weight, risk_reward_signal)
from core.physical_reward import physical_reward


class MainV3Tests(unittest.TestCase):
    def test_mask_invariance_action_gradient_independent_layers_and_roundtrip(self):
        torch.manual_seed(9)
        model = MainRiskPredictor().eval()
        state = torch.rand(2, 10, 98)
        action = torch.ones(2, 10, 1, requires_grad=True)
        mask = torch.ones(2, 10, dtype=torch.bool)
        mask[:, :6] = False
        result = model(state, action, mask)
        changed = state.clone()
        changed[:, :6] = 500
        self.assertTrue(torch.allclose(result, model(changed, action, mask), atol=1e-6))
        result.sum().backward()
        self.assertGreater(float(action.grad[:, -1].abs().sum()), 0)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        layers = model.temporal_encoder.layers
        self.assertFalse(torch.equal(layers[0].linear1.weight, layers[1].linear1.weight))
        clone = MainRiskPredictor().eval()
        clone.load_state_dict(model.state_dict())
        self.assertTrue(torch.equal(result.detach(), clone(state, action.detach(), mask)))
        self.assertEqual(float(model.temporal_attention_bias.abs().sum()), 0)

    def test_weighted_bce_has_natural_prior_optimum(self):
        # At q=pi, d/dlogit E_balanced[2*pi_y*BCE] must be zero.
        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logit = torch.nn.Parameter(torch.tensor(np.log(.1/.9), dtype=torch.float32))
                self.optimizer = torch.optim.SGD(self.parameters(), lr=0)
            def forward(self, *args):
                return self.logit.sigmoid().expand(4)
        model = Constant()
        batch = (np.zeros((4, 10, 98), np.float32), np.zeros((4, 10, 1), np.float32),
                 np.ones((4, 10), np.bool_), np.array([0, 0, 1, 1], np.float32))
        loss = prior_weighted_update(model, batch, .1, 'cpu')
        self.assertAlmostEqual(float(model.logit.grad), 0, places=6)
        self.assertAlmostEqual(loss, -.1*np.log(.1)-.9*np.log(.9), places=6)

    def test_positive_floor_preserves_rare_event_gradient(self):
        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logit = torch.nn.Parameter(torch.tensor(0.0))
                self.optimizer = torch.optim.SGD(self.parameters(), lr=0)
            def forward(self, *args):
                return self.logit.sigmoid().expand(4)
        model = Constant()
        batch = (np.zeros((4, 10, 98), np.float32), np.zeros((4, 10, 1), np.float32),
                 np.ones((4, 10), np.bool_), np.array([0, 0, 1, 1], np.float32))
        prior_weighted_update(model, batch, .0036, 'cpu', positive_prior_floor=.05)
        self.assertAlmostEqual(float(model.logit.grad), .45, places=6)
        with self.assertRaisesRegex(ValueError, 'positive_prior_floor'):
            prior_weighted_update(model, batch, .0036, 'cpu', positive_prior_floor=.5)

    def test_natural_window_eviction_censor_and_balanced_sampling(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            buffer = NaturalWindowBuffer(Path(tmp)/'data', dict(split='train', scenario_id='synthetic',
                                         seed=1, run_id='synthetic'), max_size=8)
            row = dict(state_seq=np.zeros((10,98)).tolist(), action_seq=np.zeros((10,1)).tolist(),
                       valid_mask=[True]*10)
            for label in [1, 1, 0, 0, 0, 0, 0, 0, 0]:
                buffer._write(row, label, 'synthetic', 10)
            buffer._write(row, None, 'censored', 10)
            self.assertEqual(len(buffer.natural_window), 8)
            self.assertEqual(buffer.prevalence, 1/8)
            batch = buffer.sample(2)
            self.assertEqual(float(batch[3].mean()), .5)
            self.assertIsNone(buffer.sample(4)[0])
            buffer.close()

    def test_reward_and_gate(self):
        self.assertEqual(physical_reward(10, False, 0), 0)
        self.assertEqual(physical_reward(0, False, 0), -1)
        self.assertEqual(physical_reward(10, True, 0), -10)
        self.assertEqual(physical_reward(10, False, 1), -3)
        self.assertEqual(physical_reward(-50, False, 0), -1)
        self.assertEqual(risk_weight(0), 0)
        self.assertEqual(risk_weight(100), 0)
        self.assertEqual(risk_weight(200), .5)
        self.assertEqual(risk_weight(300), 1)
        self.assertEqual(risk_reward_signal(.02, .02), 0)
        self.assertEqual(risk_reward_signal(0, .02), 0)
        self.assertEqual(risk_reward_signal(1, .02), 1)
        self.assertAlmostEqual(risk_reward_signal(.51, .02), .5)

    def test_protocol_budget(self):
        protocol = json.loads((ROOT/'tests/fixtures/main-v3.json').read_text())
        self.assertEqual(protocol['main_variant'], 'm1')
        self.assertEqual(protocol['online']['decision_steps'], 100000)
        self.assertEqual(protocol['training_seeds'], [41])

    def test_main_name_selects_protocol_implementation_without_changing_baseline(self):
        from algos.p5_models import create_p5_predictor
        self.assertIsInstance(create_p5_predictor('m1', protocol_version='main-v3'), MainRiskPredictor)
        old = create_p5_predictor('m1', protocol_version='p5-v2')
        baseline = create_p5_predictor('a_fixed_bias', protocol_version='main-v3')
        self.assertIs(type(old), type(baseline))
        self.assertEqual(set(old.state_dict()), set(baseline.state_dict()))
        self.assertTrue(torch.equal(old.temporal_attention_bias, baseline.temporal_attention_bias))
        with self.assertRaises(ValueError):
            create_p5_predictor('m3', protocol_version='main-v3')

    def test_actual_env_assigns_physical_collision_and_missing_terminal(self):
        from Env import Env
        from core.costomized_data_structures import Container, Vehicle
        for outcome in ('arrival', 'collision', 'missing'):
            with self.subTest(outcome=outcome):
                env = Env.__new__(Env)
                car = Vehicle(id='v', type='RL')
                env.config = dict(reward_version='physical-progress-v3')
                env.vehicles, env.rl_vehicles = Container(v=car), Container(v=car)
                env.previous_obs = {'v': np.zeros(98, np.float32)}
                env.previous_dones = {'v': False, '__all__': False}
                env.pre_dir_info = {'v': ('229', (), 'v')}
                env.veh_name_mapping_table = {'v': ('v', False)}
                env.min_acc, env.max_acc = -3, 3
                env.use_safety_predictor = False
                env._step, env._max_episode_steps = 0, 100
                env.inner_lane_obs, env.junction_list = {}, ['229']
                env._print_debug = env._traffic_light_program_update = env._update_obs = Mock()
                env.print_debug = False
                env.monitor = SimpleNamespace(step=Mock())
                present = ['v']
                def advance():
                    present.clear()
                env.sumo_interface = SimpleNamespace(
                    set_max_speed_all=Mock(), accl_control=Mock(), set_color=Mock(), step=advance,
                    get_vehicle_edge=lambda v: ':229_0',
                    tc=SimpleNamespace(vehicle=SimpleNamespace(getIDList=lambda: present,
                                                               getDistance=lambda v: 50)),
                    get_sim_info=lambda: SimpleNamespace(departed_vehicles_ids=[],
                        arrived_vehicles_ids=['v'] if outcome == 'arrival' else [],
                        colliding_vehicles_ids=['v'] if outcome == 'collision' else []))
                obs, rewards, dones, _, _, replay = env.step_once({'v': -3}, {'v': .2})
                self.assertAlmostEqual(rewards['v'], -11.6 if outcome == 'collision' else -1.6)
                self.assertTrue(dones['v'])
                self.assertEqual(replay['v'].shape, (98,))


if __name__ == '__main__':
    unittest.main()
