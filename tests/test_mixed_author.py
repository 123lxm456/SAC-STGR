"""Behavioral/real-RLlib checks; no formal traffic training or evaluation."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src/sac_rwb'), str(ROOT / 'scripts')]
from algos.mixed_author.observation import AuthorSnapshot, KEYWORDS, rotated_order
from algos.mixed_author.controller import command, conflict
from algos.mixed_author.reward import author_reward
from algos.mixed_author.protocol import protected_output
from algos.mixed_author.env_adapter import MixedEnvironment


class Vehicles(dict):
    def __iter__(self):
        return iter(self.values())


def vehicle(name, movement='topstraight', distance=20, speed=4, road='approach', position=0):
    return NS(id=name, type='RL', road_id=road, lane_index=0, laneposition=position,
              movement=movement, distance=distance, speed=speed)


class FakeEnvironment:
    def __init__(self):
        self.junction_list = ['j']
        self.vehicles = Vehicles(a=vehicle('a'), b=vehicle('b', distance=80),
                                 c=vehicle('c', 'rightstraight', road=':j_0', position=1.9))
        self.rl_vehicles = self.vehicles
        self.veh_waiting_juncs = {k: {'j': float(i * 10)} for i, k in enumerate(self.vehicles.keys(), 1)}
        self.map = NS(get_veh_moving_direction=lambda v: ('j', v.movement),
                      get_distance_to_intersection=lambda v: v.distance,
                      qurey_inner_edge_direction=lambda road, lane: ('straight', 'right'),
                      edge_length=lambda road: 10)
        self.sumo_interface = NS(tc=NS(vehicle=NS(getIDList=lambda: list(self.vehicles.keys()))))
        self.previous_dones = {}
        self.new_arrived = []
        self.conflict_vehids = []
        self.max_acc, self.min_acc = 3.0, -3.0
        self.controls = None
        self.queues_public_30m = {'a'}

    def convert_virtual_id_to_real_id(self, name):
        return name.split('@')[0]

    def need_to_control(self, v):
        return not v.road_id.startswith(':') and v.distance < 30

    def get_distance_to_intersection(self, v):
        return v.distance

    def step(self, controls):
        self.controls = controls
        self.veh_waiting_juncs['a']['j'] += 10
        # Public physical field may only contain actual collision reports.
        self.conflict_vehids = []
        return {'a': np.zeros(98)}, {'a': -.5}, {'a': False}, {}, {}, {'a': np.zeros(98)}


class AuthorBehaviorTests(unittest.TestCase):
    def test_100m_rv_observation_floor_cells_without_changing_public_30m_queue(self):
        env = FakeEnvironment()
        snapshot = AuthorSnapshot.capture(env)
        self.assertEqual(snapshot.queues['j']['topstraight'], 2)
        self.assertEqual(snapshot.occupancy['j']['rightstraight'][1], 1)
        self.assertEqual(snapshot.occupancy['j']['rightstraight'][2], 0)
        self.assertEqual(env.queues_public_30m, {'a'})
        encoded = snapshot.encode('j', 'topstraight')
        self.assertEqual(encoded.shape, (96,))
        self.assertAlmostEqual(float(encoded[8]), 15 / 200)
        self.assertEqual(float(encoded[16 + 2 * 10 + 1]), 1)

    def test_all_eight_rotations_are_permutations_with_ego_first(self):
        for movement in KEYWORDS:
            order = rotated_order(movement)
            self.assertEqual(order[0], movement)
            self.assertEqual(set(order), set(KEYWORDS))
            self.assertEqual(len(set(order)), 8)

    def test_flexible_priority_uses_three_cells_others_eight_and_source_tie(self):
        snapshot = AuthorSnapshot.capture(FakeEnvironment())
        snapshot.occupancy['j']['rightstraight'] = [0] * 10
        snapshot.occupancy['j']['rightstraight'][4] = 1
        snapshot.waits['j']['topstraight'] = 50
        self.assertFalse(conflict(snapshot, 'j', 'topstraight'))
        self.assertTrue(conflict(snapshot, 'j', 'topstraight', 'standard'))
        snapshot.waits['j']['topstraight'] = 0
        self.assertTrue(conflict(snapshot, 'j', 'topstraight'))
        self.assertFalse(conflict(snapshot, 'j', 'topstraight', 'off'))
        snapshot.waits['j'] = dict.fromkeys(KEYWORDS, 0.0)
        self.assertEqual(snapshot.largest_wait_direction('j'), 'leftleft')

    def test_source_soft_stop_and_common_vs_author_execution(self):
        expected = -4 ** 2 / (2 * (20 - 3) + 1e-5)
        self.assertAlmostEqual(command(0, 4, 20, False)['executed_acceleration'], expected)
        self.assertEqual(command(1, 4, 20, False)['executed_acceleration'], 3)
        self.assertEqual(command(1, 4, 20, False, 'author')['executed_acceleration'], 100)
        self.assertEqual(command(0, 8, 6, False)['executed_acceleration'], -3)
        self.assertEqual(command(0, 8, 6, False, 'author')['executed_acceleration'], -100)

    def test_next_wait_reward_requested_action_and_terminal_rules(self):
        self.assertEqual(author_reward(1, 100, True), -.5)
        self.assertEqual(author_reward(0, 100, False), -.5)
        self.assertEqual(author_reward(1, 300, False), 1)
        self.assertEqual(author_reward(1, 100, True, 'arrived'), 0)
        self.assertEqual(author_reward(1, 100, False, 'removed'), -1)

    def test_bridge_preserves_request_and_separates_shield_from_physical_conflict(self):
        env = FakeEnvironment()
        bridge = MixedEnvironment(env)
        states = bridge.observations({'a': np.zeros(98)})
        states, rewards, dones, next_states, commands = bridge.step({'a': 1})
        self.assertTrue(commands['a']['shield_override'])
        self.assertLess(env.controls['a'], 0)
        self.assertEqual(commands['a']['requested_action'], 1)
        self.assertEqual(env.conflict_vehids, [])
        self.assertAlmostEqual(rewards['a'], 20 / 200 - 1)
        self.assertEqual(commands['a']['physical_reward'], -.5)
        self.assertEqual(next_states['a'].shape, (96,))
        self.assertFalse(dones['a'])

    def test_output_cannot_overlap_historical_data(self):
        with tempfile.TemporaryDirectory() as name:
            baseline = Path(name) / 'history'
            for path in (baseline, baseline / 'new', baseline.parent):
                with self.assertRaises(ValueError):
                    protected_output(path, baseline)
            self.assertEqual(protected_output(Path(name) / 'new', baseline), Path(name) / 'new')

    def test_unknown_uncontrolled_roads_are_not_observation_groups(self):
        env = FakeEnvironment()
        original = env.map.get_veh_moving_direction
        env.map.get_veh_moving_direction = lambda v: ([], []) if v.id == 'b' else original(v)
        self.assertEqual(AuthorSnapshot.capture(env).queues['j']['topstraight'], 1)

    def test_prepare_and_verify_copy_route_bytes_and_reject_changes(self):
        from algos.mixed_author.protocol import prepare, verify, sha, BASELINE
        with tempfile.TemporaryDirectory() as name:
            run = Path(name) / 'mixed'
            plan = prepare(run)
            self.assertEqual(verify(run), plan)
            self.assertEqual(plan['protocol']['online']['decision_steps'], 200000)
            self.assertEqual(plan['protocol']['evaluation']['simulation_steps'], 1000)
            for split in ('train', 'test-nominal'):
                self.assertEqual(sha(run / 'scenarios' / split / 'routes.xml'),
                                 sha(ROOT / 'experiments' / BASELINE / 'scenarios' / split / 'routes.xml'))
            config = run / 'scenarios/train/osm.sumocfg'
            config.write_bytes(config.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'evidence changed'):
                verify(run)

    def test_loader_requires_real_adapter_and_source_hash(self):
        from algos.system_baselines import require_mixed_adapter
        with self.assertRaises(NotImplementedError):
            require_mixed_adapter()
        from algos.mixed_author.protocol import prepare
        with tempfile.TemporaryDirectory() as name:
            spec = prepare(Path(name) / 'mixed')['protocol']['mixed']
            self.assertTrue(callable(require_mixed_adapter(spec).train))
            spec['adapter_sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'source hash'):
                require_mixed_adapter(spec)

    def test_rehashed_budget_or_disabled_mechanism_cannot_enter_formal_run(self):
        from algos.mixed_author.protocol import prepare, verify, atomic_json, canonical_hash
        for key in ('budget', 'mechanism'):
            with tempfile.TemporaryDirectory() as name:
                run = Path(name) / 'mixed'
                plan = prepare(run)
                if key == 'budget':
                    plan['protocol']['online']['decision_steps'] = 1000
                else:
                    plan['protocol']['mixed']['mechanism'] = 'off'
                plan['protocol_sha256'] = canonical_hash(plan['protocol'])
                atomic_json(run / 'plan.json', plan)
                with self.assertRaisesRegex(ValueError, 'control protocol changed'):
                    verify(run)


@unittest.skipUnless(importlib.util.find_spec('ray') is not None, 'Requires isolated ray==2.5.0 functional environment')
class RealAuthorLearnerTests(unittest.TestCase):
    def test_cuda_policy_real_update_when_available(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        from algos.mixed_author.learner import AuthorLearner
        learner = AuthorLearner('cuda', 11)
        self.assertEqual(learner.policy.device.type, 'cuda')
        states = {str(k): np.full(96, k / 32, np.float32) for k in range(32)}
        actions = learner.actions(states, False)
        learner.record(states, actions, dict.fromkeys(states, -.25), states, dict.fromkeys(states, False))
        learner.decisions = 1001
        result = learner.update()
        self.assertTrue(np.isfinite(result['dqn_loss']))
        restored = AuthorLearner('cpu', 11)
        restored.restore(learner.state(), training=False)
        for key, value in learner.policy.get_weights().items():
            np.testing.assert_array_equal(value, restored.policy.get_weights()[key])

    def test_real_c51_per_double_dueling_update_target_and_resume(self):
        import torch
        from algos.mixed_author.learner import AuthorLearner
        torch.set_num_threads(1)
        np.random.seed(7)
        torch.manual_seed(7)
        learner = AuthorLearner('cpu', 7)
        self.assertEqual(learner.config['num_atoms'], 51)
        self.assertEqual(learner.config['hiddens'], [512] * 3)
        self.assertFalse(learner.config['noisy'])
        states = {str(k): np.random.uniform(0, 1, 96).astype(np.float32) for k in range(32)}
        actions = learner.actions(states, True)
        rewards = {k: float(i % 3 - 1) for i, k in enumerate(states)}
        terminals = {k: i % 2 == 0 for i, k in enumerate(states)}
        learner.record(states, actions, rewards, states, terminals, epoch_end=True)
        self.assertIsNone(learner.update())
        learner.decisions = 1500
        weights = copy.deepcopy(learner.policy.get_weights())
        result = learner.update()
        self.assertTrue(np.isfinite(result['dqn_loss']))
        self.assertEqual(learner.updates, 1)
        self.assertEqual(learner.target_updates, 1)
        self.assertTrue(any(not np.array_equal(v, learner.policy.get_weights()[k]) for k, v in weights.items()))
        state = learner.state()
        resumed = AuthorLearner('cpu', 7)
        resumed.restore(state)
        self.assertEqual(learner.actions(states, False), resumed.actions(states, False))
        self.assertEqual(resumed.agent_steps, 32)
        # Identical replay/RNG yields identical next optimizer update after restore.
        import random
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        left = learner.update()
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
        right = resumed.update()
        self.assertAlmostEqual(left['dqn_loss'], right['dqn_loss'], places=6)


class SyntheticAdapterLoopTests(unittest.TestCase):
    def test_train_epoch_checkpoint_resume_and_fixed_physical_test_loop(self):
        """Synthetic fake policy/dynamics; exercises real journals and worker code."""
        from algos.mixed_author.adapter import MixedAdapter
        from algos.mixed_author.protocol import prepare

        class Policy:
            model = 'synthetic model, no learning'
            def get_weights(self): return {'p': np.asarray([1.0])}

        class Learner:
            def __init__(self, *args):
                self.policy, self.config = Policy(), {}
                self.decisions = self.agent_steps = self.updates = self.target_updates = 0
            def actions(self, states, explore): return dict.fromkeys(states, 1)
            def record(self, states, *args, **kwargs):
                self.decisions += 1
                self.agent_steps += len(states)
            def update(self): return None
            def epsilon(self): return .5
            def state(self): return {'decisions': self.decisions, 'agent_steps': self.agent_steps}
            def restore(self, state, training=True):
                self.decisions, self.agent_steps = state['decisions'], state['agent_steps']

        class Bridge:
            def __init__(self, scene, seed, observer=None, execution='common'):
                self.env = NS(config={'physical_observer': observer}, env_step=0, close=lambda: None,
                              sumo_interface=NS(tc=NS(simulation=NS(getMinExpectedNumber=lambda: 10))))
            def physical_step(self):
                self.env.env_step += 1
                row = dict(step=self.env.env_step, pairs=[], collided=[], arrived=[], departed=['a'],
                           vehicles=1, speed_sum=4.0, groups=32, queue_sum=1, wait_sum=0,
                           reference_conflicts=0, intersection_entries=1)
                observer = self.env.config['physical_observer']
                observer.metrics.add(row)
                observer.stream.write(json.dumps(row) + '\n')
            def reset(self):
                self.env.env_step = 0
                self.physical_step(); self.physical_step()
                return {'a': np.zeros(96, np.float32)}
            def step(self, actions=None):
                self.physical_step()
                actions = actions or {}
                states = {} if self.env.env_step == 4 else {'a': np.zeros(96, np.float32)}
                return (states, dict.fromkeys(actions, -.25), dict.fromkeys(actions, False),
                        {k: np.zeros(96, np.float32) for k in actions},
                        {k: dict(physical_reward=-.5, shield_override=False) for k in actions})

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            protocol = prepare(root / 'plan')['protocol']
            protocol['profile'] = 'SYNTHETIC_FUNCTIONAL_ONLY'
            protocol['online'] = dict(episodes=2, episode_decisions=3, decision_steps=6)
            protocol['evaluation']['simulation_steps'] = 8
            adapter = MixedAdapter(protocol['mixed'])
            with patch('algos.mixed_author.learner.AuthorLearner', Learner), patch(
                    'algos.mixed_author.env_adapter.create_environment', Bridge):
                adapter.train(protocol, {}, 11, root / 'train')
                result = json.loads((root / 'train/result.json').read_text())
                self.assertEqual(result['decision_steps'], 6)
                self.assertEqual(result['completed_epochs'], 2)
                epochs = json.loads((root / 'train/training-summary.json').read_text())
                self.assertEqual(epochs[0]['tensorboard_directory'], epochs[1]['tensorboard_directory'])
                # Crash-after-final-checkpoint-before-result publication regression.
                (root / 'train/result.json').unlink()  # This test's synthetic file only.
                adapter.train(protocol, {}, 11, root / 'train', resume=True)
                adapter.evaluate(protocol, {'scenario_id': 'synthetic'}, 11, root / 'train', root / 'test')
                result = json.loads((root / 'test/result.json').read_text())
                self.assertEqual(result['metrics']['simulation_steps'], 8)
                self.assertEqual(result['metrics']['group_time_samples'], 256)
                self.assertEqual(result['policy_updates'], 0)
                self.assertEqual(result['requested_batches'], 5)  # reset2 + 6 steps, one idle
                with self.assertRaises(FileExistsError):
                    adapter.evaluate(protocol, {}, 11, root / 'train', root / 'test')


if __name__ == '__main__':
    unittest.main(verbosity=2)
