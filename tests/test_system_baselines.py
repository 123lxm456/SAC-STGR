"""Behavioral checks for the required system references; no traffic-performance claims."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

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
    def test_server_like_saturated_probability_overflow_is_not_repaired_by_float64_alone(self):
        model = PPOAgent(epochs=1, target_kl=.01)
        with torch.no_grad():
            for p in model.actor.parameters():
                p.zero_()
            model.actor[-1].bias.fill_(26.3)
            model.log_std.fill_(-1.2688)
        states = np.zeros((8, 98), np.float32)
        actions, info = model.sample_actions(states)
        old_distribution = model._distribution(model._states(states))
        wrong_old = model._log_prob(old_distribution, torch.tensor(actions)).detach()
        with torch.no_grad():
            model.actor[-1].bias.sub_(.45)
        new_distribution = model._distribution(model._states(states))
        wrong_new = model._log_prob(new_distribution, torch.tensor(actions))
        self.assertGreater(float((wrong_new - wrong_old).min()), 88.)
        self.assertFalse(torch.isfinite(model._policy_loss(wrong_new, wrong_old, -torch.ones(8))))
        latent = torch.tensor(info['latent_action'])
        correct_new = model._latent_log_prob(new_distribution, latent)
        correct_old = torch.tensor(info['log_prob'])
        self.assertTrue(torch.isfinite(model._policy_loss(correct_new, correct_old, -torch.ones(8))))

    def test_saturated_tanh_uses_real_latent_and_unchanged_policy_ratio_is_one(self):
        for mean in (-26.3, 26.3):
            model = PPOAgent(epochs=1, target_kl=.01)
            with torch.no_grad():
                for p in model.actor.parameters():
                    p.zero_()
                model.actor[-1].bias.fill_(mean)
                model.log_std.fill_(-1.2688)
            states = np.zeros((8, 98), np.float32)
            actions, info = model.sample_actions(states)
            self.assertTrue(np.all(np.abs(actions) == 1))
            for i in range(8):
                model.record(states[i], actions[i], 1. if i % 2 else -1., states[i],
                             True, ('saturated', i),
                             policy_info={key: values[i] for key, values in info.items()})
            distribution = model._distribution(model._states(states))
            latent = torch.tensor([r['latent_action'] for r in model.rollout])
            old = torch.tensor([r['log_prob'] for r in model.rollout])
            actual = model._latent_log_prob(distribution, latent)
            torch.testing.assert_close(actual - old, torch.zeros(8), atol=1e-5, rtol=0)
            # Reproduce the v3 failure precursor: inverse of clipped tanh is
            # ~7.25 instead of the actually sampled ~26, yielding logp < -1000.
            wrong = model._log_prob(distribution, torch.tensor(actions))
            self.assertLess(float(wrong.max()), -1000.)
            with self.assertRaisesRegex(ValueError, 'original policy_info'):
                model.record(states[0], actions[0], 1., states[0], True, 'missing')
            result = model.update()
            self.assertGreater(result['updates'], 0)
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters))

    def test_kl_guard_stops_before_extreme_ratio_or_optimizer_step(self):
        from algos.system_baselines import _PPOKLStop
        model = PPOAgent(epochs=1, target_kl=.01)
        states = torch.zeros(8, 98)
        distribution = model._distribution(states)
        old_means = distribution.loc.detach().clone()
        old_stds = distribution.scale.detach().clone()
        latent = old_means.clone()
        log_prob = model._latent_log_prob(distribution, latent).detach()
        with torch.no_grad():
            model.actor[-1].bias.add_(20.)
        from unittest.mock import patch
        with patch.object(model.optimizer, 'step') as step, \
                patch.object(model, '_policy_loss') as policy_loss:
            with self.assertRaises(_PPOKLStop):
                model._optimize_minibatch(states, latent.tanh(), log_prob,
                    -torch.ones(8), torch.ones(8), latent, old_means, old_stds)
            step.assert_not_called()
            policy_loss.assert_not_called()

    def test_kl_early_stop_is_reported_and_does_not_change_environment_budget(self):
        model = PPOAgent(epochs=10, batch_size=2, target_kl=.01)
        states = np.zeros((4, 98), np.float32)
        actions, info = model.sample_actions(states)
        for i in range(4):
            model.record(states[i], actions[i], float(i), states[i], True, i,
                         policy_info={key: values[i] for key, values in info.items()})
        # Simulate excessive drift after collecting the rollout, before update.
        with torch.no_grad():
            model.actor[-1].bias.add_(20.)
        result = model.update()
        self.assertEqual(result['updates'], 0)
        self.assertTrue(result['kl_early_stop'])
        self.assertGreater(result['stopped_kl'], .015)
        self.assertEqual(len(model.rollout), 0)

    def test_ppo_finite_large_gradients_overflow_old_norm_but_clip_correctly(self):
        model = PPOAgent(epochs=1)
        model.log_std.grad = torch.full_like(model.log_std, 1e25)
        p = model.actor[0].weight
        p.grad = torch.full_like(p, 1e25)
        old_parameter = torch.nn.Parameter(torch.zeros_like(p))
        old_parameter.grad = p.grad.clone()
        old_norm = torch.nn.utils.clip_grad_norm_([old_parameter], .5)
        self.assertFalse(torch.isfinite(old_norm))
        expected_norm = torch.sqrt(model.log_std.grad.double().square().sum() + p.grad.double().square().sum())
        actual_norm = model._clip_gradients()
        self.assertAlmostEqual(actual_norm / float(expected_norm), 1.0, places=12)
        clipped_norm = torch.sqrt(model.log_std.grad.double().square().sum() + p.grad.double().square().sum())
        self.assertAlmostEqual(float(clipped_norm), .5, places=6)
        self.assertGreater(float(p.grad.abs().max()), 0)

    def test_ppo_stable_norm_matches_reference_and_rejects_true_nan(self):
        model = PPOAgent(epochs=1)
        model.log_std.grad = torch.tensor([3.], device=model.device)
        model._clip_gradients()
        torch.testing.assert_close(model.log_std.grad, torch.tensor([.5]), atol=1e-6, rtol=1e-6)
        model.log_std.grad = torch.tensor([float('nan')])
        from algos.system_baselines import PPONumericalError
        with self.assertRaisesRegex(PPONumericalError, 'gradient elements in log_std'):
            model._clip_gradients()

    def test_ppo_clipped_tail_reproduces_old_nan_and_has_finite_fixed_gradient(self):
        model = PPOAgent(epochs=1)
        delta = torch.tensor([100.0], requires_grad=True)
        ratio = delta.exp()
        old_loss = -torch.minimum(ratio, ratio.clamp(.8, 1.2)).mean()
        self.assertTrue(torch.isfinite(old_loss))
        old_loss.backward()
        self.assertFalse(torch.isfinite(delta.grad).all())
        delta = torch.tensor([100.0, -100.0, 100.0], requires_grad=True)
        loss = model._policy_loss(delta, torch.zeros(3), torch.tensor([1., -1., 0.]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(delta.grad).all())
        torch.testing.assert_close(delta.grad, torch.zeros(3))

    def test_ppo_log_surrogate_matches_original_values_and_gradients(self):
        model = PPOAgent(epochs=1)
        delta = torch.tensor([-2., -.1, .1, 2., -2., -.1, .1, 2.], requires_grad=True)
        advantages = torch.tensor([1., 1., 1., 1., -1., -1., -1., -1.])
        ratio = delta.exp()
        original = -torch.minimum(ratio * advantages, ratio.clamp(.8, 1.2) * advantages).mean()
        expected = torch.autograd.grad(original, delta)[0]
        fixed = model._policy_loss(delta, torch.zeros_like(delta), advantages)
        actual = torch.autograd.grad(fixed, delta)[0]
        torch.testing.assert_close(fixed, original)
        torch.testing.assert_close(actual, expected)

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

    def test_fcfs_route_lane_change_uses_sumo_link_on_actual_network(self):
        network = ROOT / 'src/sac_rwb/real_data/CSeditClean_1.net_threelegs.xml'
        controller = FCFSController(network)
        # The reported vehicle has a left-turn route. Lanes 0/1 on this edge
        # only connect straight; SUMO may not have completed the lane change.
        car = SimpleNamespace(road_id='229357869#5', lane_index=1)
        tc = SimpleNamespace(getRoute=lambda _: ['229357869#5', '978613917#1'],
                             getRouteIndex=lambda _: 0,
                             getNextLinks=lambda _: [('978613917#1_1', ':229_2_0')])
        env = SimpleNamespace(vehicles={'v': car}, sumo_interface=SimpleNamespace(
            tc=SimpleNamespace(vehicle=tc)))
        movement = controller.network.vehicle_movement(env, 'v')
        self.assertEqual(movement, ('229', 2, '978613917#1', 1))
        # Once aligned, use the exact current-lane connection as before.
        car.lane_index = 3
        self.assertEqual(controller.network.vehicle_movement(env, 'v'),
                         ('229', 3, '978613917#1', 2))
        car.lane_index = 1
        # A later link, mismatched downstream lane, or missing link is not a
        # license to select an arbitrary movement or silently accelerate.
        for links in ([], [('bad_0', ':229_2_0')],
                      [('bad_0', ':bad_0_0'), ('978613917#1_1', ':229_2_0')]):
            tc.getNextLinks = lambda _, links=links: links
            with self.assertRaisesRegex(ValueError, 'cannot resolve SUMO upcoming link'):
                controller.network.vehicle_movement(env, 'v')

    def test_fcfs_old_sumo_best_lane_offset_and_continuation(self):
        network = ROOT / 'src/sac_rwb/real_data/CSeditClean_1.net_threelegs.xml'
        controller = FCFSController(network)
        car = SimpleNamespace(road_id='229357869#5', lane_index=1)
        # No getNextLinks method: model an older SUMO TraCI client.
        tc = SimpleNamespace(getRoute=lambda _: ['229357869#5', '978613917#1'],
                             getRouteIndex=lambda _: 0)
        env = SimpleNamespace(vehicles={'v': car}, sumo_interface=SimpleNamespace(
            tc=SimpleNamespace(vehicle=tc)))
        best = [('229357869#5_1', 30., 0., 1, False, ('229357869#5_1',)),
                ('229357869#5_2', 100., 0., 0, True,
                 ('229357869#5_2', '978613917#1_1'))]
        tc.getBestLanes = lambda _: best
        self.assertEqual(controller.network.vehicle_movement(env, 'v'),
                         ('229', 2, '978613917#1', 1))
        # Do not pick a different legal lane when the reported offset or
        # continuation does not identify it.
        best[0] = ('229357869#5_1', 30., 0., 2, False, ())
        with self.assertRaisesRegex(ValueError, 'cannot resolve SUMO upcoming link'):
            controller.network.vehicle_movement(env, 'v')

    def test_fcfs_new_client_old_server_unsupported_0x33_is_cached(self):
        from traci.exceptions import TraCIException, FatalTraCIError
        network = ROOT / 'src/sac_rwb/real_data/CSeditClean_1.net_threelegs.xml'
        controller = FCFSController(network)
        tc = SimpleNamespace(getRoute=lambda _: ['229357869#5', '978613917#1'],
                             getRouteIndex=lambda _: 0,
                             getBestLanes=lambda _: [
                                 ('229357869#5_1', 30., 0., 1, False, ()),
                                 ('229357869#5_2', 100., 0., 0, True,
                                  ('229357869#5_2', '978613917#1_1'))])
        tc.getNextLinks = Mock(side_effect=TraCIException(
            'Get Vehicle Variable: unsupported variable 0x33 specified', 0xa4, 'Error'))
        env = SimpleNamespace(vehicles={'v': SimpleNamespace(road_id='229357869#5', lane_index=1)},
                              sumo_interface=SimpleNamespace(tc=SimpleNamespace(vehicle=tc)))
        for _ in range(2):
            self.assertEqual(controller.network.vehicle_movement(env, 'v'),
                             ('229', 2, '978613917#1', 1))
        self.assertEqual(tc.getNextLinks.call_count, 1)
        for error in (TraCIException("Vehicle 'v' is not known", 0xa4, 'Error'),
                      FatalTraCIError('Connection closed by SUMO')):
            other = FCFSController(network)
            tc.getNextLinks = Mock(side_effect=error)
            with self.assertRaises(type(error)):
                other.network.vehicle_movement(env, 'v')

    def test_fcfs_multiple_destination_lanes_follow_sumo_choice_and_keep_conflicts(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            network = Path(tmp) / 'network.xml'
            network.write_text(NETWORK.replace('</junction>', '<request index="2" foes="010"/></junction>')
                               .replace('</net>', '<connection from="a" fromLane="0" to="x" '
                                        'toLane="1" via=":j_2_0"/></net>'))
            controller = FCFSController(network, junction_ids=['j'])
            env, cars, lanes = self._env()
            env.sumo_interface.tc.vehicle.getNextLinks = lambda _: [('x_1', ':j_2_0')]
            movement = controller.network.vehicle_movement(env, 'old')
            # Incoming a_0 has two links, so b_0 is now request index 2.
            self.assertEqual(movement, ('j', 1, 'x', 1))
            self.assertTrue(controller.network.conflicts(movement, ('j', 2, 'y', 0)))
            lanes['occupied'] = ':j_1_0'
            self.assertLess(controller.actions(env, {'old': np.zeros(98)})['old'], 0)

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
