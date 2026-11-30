"""Behavioral checks for the required system references; no traffic-performance claims."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.system_baselines import PPOAgent, FCFSController, require_mixed_adapter, MIXED_DOI


NETWORK = '''<net>
<junction id="j" incLanes="a_0 b_0" intLanes=":j_0_0 :j_1_0">
 <request index="0" foes="10"/><request index="1" foes="01"/>
</junction>
<connection from="a" fromLane="0" to="x" toLane="0" via=":j_0_0" tl="j" linkIndex="0"/>
<connection from="b" fromLane="0" to="y" toLane="0" via=":j_1_0" tl="j" linkIndex="1"/>
</net>'''


class SystemBaselineTests(unittest.TestCase):
    def test_ppo_gae_keeps_vehicle_trajectories_separate_and_respects_terminal(self):
        model = PPOAgent(gamma=1.0, gae_lambda=1.0, epochs=1)
        model.rollout = [dict(reward=1, done=False, trajectory_id=('episode', 'a'), value=0, next_value=0),
                         dict(reward=100, done=True, trajectory_id=('episode', 'b'), value=0, next_value=0),
                         dict(reward=2, done=True, trajectory_id=('episode', 'a'), value=0, next_value=0),
                         dict(reward=50, done=True, trajectory_id=('episode', 'a'), value=0, next_value=0)]
        advantages, returns = model._advantages()
        np.testing.assert_allclose(advantages, [3, 100, 2, 50])
        np.testing.assert_allclose(returns, advantages)

    def test_ppo_rollout_bootstraps_without_a_terminal(self):
        model = PPOAgent(gamma=.9, gae_lambda=.95, epochs=1)
        model.rollout = [dict(reward=1, done=False, trajectory_id='a', value=2, next_value=4)]
        advantages, returns = model._advantages()
        np.testing.assert_allclose(advantages, [2.6], atol=1e-6)
        np.testing.assert_allclose(returns, [4.6], atol=1e-6)

    def test_ppo_updates_real_parameters_and_frozen_checkpoint_roundtrip(self):
        torch.manual_seed(71)
        model = PPOAgent(epochs=2, batch_size=4)
        states = np.random.RandomState(17).normal(size=(8, 98)).astype(np.float32)
        actions = model.select_action(states)
        self.assertTrue(np.isfinite(actions).all())
        self.assertTrue((np.abs(actions) < 1).all())
        before = [p.detach().clone() for p in model.parameters]
        for index, (state, action) in enumerate(zip(states, actions)):
            model.record(state, action, 1.0 if index % 2 else -1.0,
                         state / 2, index == 7, ('episode', 'v'))
        result = model.update()
        self.assertEqual(result['updates'], 4)
        self.assertEqual(len(model.rollout), 0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, model.parameters)))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters))
        expected = model.select_action(states, deterministic=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            checkpoint = Path(tmp) / 'ppo.pth'
            model.save(checkpoint)
            other = PPOAgent(epochs=2, batch_size=4)
            other.load(checkpoint)
            np.testing.assert_array_equal(expected, other.select_action(states, deterministic=True))
        self.assertGreater(model.parameter_count, 0)
        self.assertEqual(model.update()['updates'], 0)

    def test_ppo_rejects_discrete_substitute_and_invalid_observation(self):
        with self.assertRaisesRegex(ValueError, 'mixed uses author'):
            PPOAgent(discrete=True)
        with self.assertRaises(ValueError):
            PPOAgent().select_action(np.zeros((1, 96)))

    def _env(self):
        cars = {'old': SimpleNamespace(road_id='a', lane_index=0, speed=3),
                'new': SimpleNamespace(road_id='b', lane_index=0, speed=3)}
        lanes = {'old': 'a_0', 'new': 'b_0'}
        env = SimpleNamespace(vehicles=cars, rl_vehicles={'old': cars['old']}, env_step=1,
                              max_acc=3, min_acc=-3,
                              map=SimpleNamespace(get_veh_moving_direction=lambda vehicle: ('j', 'unused')),
                              need_to_control=lambda vehicle: not vehicle.road_id.startswith(':'),
                              convert_virtual_id_to_real_id=lambda virtual: virtual.split('@')[0],
                              get_distance_to_intersection=lambda vehicle: 3)
        routes = {'old': ['a', 'x'], 'new': ['b', 'y']}
        env.sumo_interface = SimpleNamespace(tc=SimpleNamespace(vehicle=SimpleNamespace(
            getRoute=lambda vehicle: routes[vehicle], getRouteIndex=lambda vehicle: 0,
            getIDList=lambda: list(lanes), getLaneID=lambda vehicle: lanes[vehicle])))
        return env, cars, lanes

    def test_fcfs_uses_control_zone_arrival_even_before_action_eligibility(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            network = Path(tmp) / 'network.xml'
            network.write_text(NETWORK)
            controller = FCFSController(network, junction_ids=['j'])
            env, cars, lanes = self._env()
            controller.observe(env)  # old is already inside control zone, not yet a queue head
            env.env_step = 2
            env.rl_vehicles['new'] = cars['new']
            controller.observe(env)
            # New appears first in the input mapping. Actual arrival takes priority.
            actions = controller.actions(env, {'new': np.zeros(98), 'old': np.zeros(98)})
            self.assertEqual(actions['old'], 3)
            self.assertLess(actions['new'], 0)
            self.assertEqual(controller.arrivals['old'][0], 1)
            self.assertTrue(controller.network.conflicts(('j', 0, 'x', 0), ('j', 1, 'y', 0)))
            controller.reset()
            self.assertEqual(controller.arrivals, {})

    def test_fcfs_respects_occupied_internal_lane_and_fails_on_unknown_movement(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            network = Path(tmp) / 'network.xml'
            network.write_text(NETWORK)
            controller = FCFSController(network, junction_ids=['j'])
            env, cars, lanes = self._env()
            lanes['occupied'] = ':j_1_0'
            actions = controller.actions(env, {'old': np.zeros(98)})
            self.assertLess(actions['old'], 0)
            lanes['occupied'] = ':j_9_0'
            with self.assertRaisesRegex(ValueError, 'occupied internal lane'):
                controller.actions(env, {'old': np.zeros(98)})

    def test_fcfs_forgets_disappeared_vehicle_before_same_id_returns(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            network = Path(tmp) / 'network.xml'
            network.write_text(NETWORK)
            controller = FCFSController(network, junction_ids=['j'])
            env, cars, lanes = self._env()
            controller.observe(env)
            self.assertEqual(controller.arrivals['old'][0], 1)
            # SUMO has removed the car, but Env may retain a stale RL object.
            del lanes['old']
            env.env_step = 2
            controller.observe(env)
            self.assertNotIn('old', controller.arrivals)
            lanes['old'] = 'a_0'
            env.env_step = 3
            controller.observe(env)
            self.assertEqual(controller.arrivals['old'][0], 3)

    def test_fcfs_parses_the_actual_common_network(self):
        network = ROOT / 'src/sac_rwb/real_data/CSeditClean_1.net_threelegs.xml'
        controller = FCFSController(network)
        self.assertEqual({key[0] for key in controller.network.foes}, {'229', '499', '332', '334'})
        self.assertGreater(len(controller.network.connections), 0)
        self.assertGreater(len(controller.network.internal), 0)

    def test_fcfs_request_indices_and_foes_match_independent_sumolib_on_actual_network(self):
        # Signal linkIndex and request index differ at junction 334. Check the
        # pure-XML reader against SUMO's independently maintained network reader.
        import sumolib
        network = ROOT / 'src/sac_rwb/real_data/CSeditClean_1.net_threelegs.xml'
        reference = sumolib.net.readNet(str(network), withInternal=True)
        controller = FCFSController(network)
        for junction in ('229', '499', '332', '334'):
            node = reference.getNode(junction)
            movements = []
            for connection in node.getConnections():
                if connection.getFrom().getID().startswith(':'):
                    continue
                via = connection.getViaLaneID()
                if not via:
                    continue  # Direct bypass links have no internal request movement.
                expected = connection.getJunctionIndex()
                actual = next(iter(controller.network.internal[via]))
                self.assertEqual(actual[:2], (junction, expected), via)
                movements.append(actual)
            for first in movements:
                for second in movements:
                    expected = (first[1] == second[1] or first[2:] == second[2:]
                                or node.areFoes(first[1], second[1])
                                or node.areFoes(second[1], first[1]))
                    self.assertEqual(controller.network.conflicts(first, second), expected,
                                     (junction, first, second))
        self.assertEqual(next(iter(controller.network.internal[':334_0_0']))[1], 0)
        self.assertEqual(next(iter(controller.network.internal[':334_5_0']))[1], 5)

    def test_fcfs_ignores_permuted_traffic_light_signal_indices(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            network = Path(tmp) / 'network.xml'
            # Same movements and foes, arbitrary different traffic signal order.
            network.write_text(NETWORK.replace('linkIndex="0"', 'linkIndex="7"')
                                      .replace('linkIndex="1"', 'linkIndex="9"'))
            controller = FCFSController(network, junction_ids=['j'])
            self.assertEqual(next(iter(controller.network.internal[':j_0_0']))[1], 0)
            self.assertEqual(next(iter(controller.network.internal[':j_1_0']))[1], 1)

    def test_missing_or_misidentified_mixed_adapter_cannot_run(self):
        for spec in (None, {}, dict(status='requires_author_adapter')):
            with self.assertRaisesRegex(NotImplementedError, 'no substitute policy'):
                require_mixed_adapter(spec)
        with self.assertRaisesRegex(ValueError, 'algorithm'):
            require_mixed_adapter(dict(status='configured', doi=MIXED_DOI, algorithm='PPO'))


if __name__ == '__main__':
    unittest.main()
