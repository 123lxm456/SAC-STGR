"""Source reward, revision isolation and complete measured plotting contracts."""
from contextlib import redirect_stdout
from io import StringIO
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
sys.path.insert(0, str(ROOT / 'scripts'))
from Env import Env
from algos.experiment_scope import validate_protocol
from algos.p5_metrics import PhysicalMetrics
from algos.p5_experiment import make_directory
from test_p5_worker import FakeEnv, FakeAgent
import p5_worker
from plot_run_metrics import training, plot
from export_test_curves import export


class SourceAlignmentTests(unittest.TestCase):
    def test_removed_cached_vehicle_is_not_counted_as_physical_queue_occupant(self):
        from core.costomized_data_structures import Container, Vehicle
        env = Env.__new__(Env)
        env.junction_list, env.keywords_order = [], []
        env.vehicles = Container(ghost=Vehicle(id='ghost', type='RL', road_id='cached-road'))
        env.sumo_interface = SimpleNamespace(tc=SimpleNamespace(
            vehicle=SimpleNamespace(getIDList=lambda: [])))
        # Any attempt to resolve the ghost's stale edge would fail; it must
        # be excluded before traffic groups or waiting times are constructed.
        env._update_obs()
        self.assertEqual(env.inner_lane_obs, {})

    def test_reward_matches_author_code_including_action_signed_conflict_term(self):
        env = Env.__new__(Env)
        env.max_acc, env.reward_record = 3., {}
        # First group has the greatest wait -> author rank_of_first returns 8.
        waits = [8, 7, 6, 5, 4, 3, 2, 1]
        for action in (-3., 0., 3.):
            for conflict in (0, 1):
                actual = env.reward_compute(SimpleNamespace(id='v'), waits, action,
                                            '229', 'topstraight', .25, conflict)
                expected = (8 - 5.5) * action / 3 - .75 + (10 if not conflict else -10) * action / 3
                self.assertAlmostEqual(actual, expected)

    def test_removed_vehicle_keeps_terminal_transition_and_measured_zero_source_reward(self):
        from unittest.mock import Mock
        from core.costomized_data_structures import Container, Vehicle
        env = Env.__new__(Env)
        car = Vehicle(id='v', type='RL')
        env.config = dict(reward_version='source-reward-v1')
        env.vehicles, env.rl_vehicles = Container(v=car), Container(v=car)
        env.previous_obs = {'v': np.zeros(98, np.float32)}
        env.previous_dones = {'v': False, '__all__': False}
        env.pre_dir_info = {'v': ('229', (), 'v')}
        env.veh_name_mapping_table = {'v': ('v', False)}
        env.min_acc, env.max_acc, env.use_safety_predictor = -3, 3, False
        env._step, env._max_episode_steps = 0, 100
        env.inner_lane_obs, env.junction_list = {}, ['229']
        env._print_debug = env._traffic_light_program_update = env._update_obs = Mock()
        env.monitor, env.print_debug = SimpleNamespace(step=Mock()), False
        present = ['v']
        env.sumo_interface = SimpleNamespace(
            set_max_speed_all=Mock(), accl_control=Mock(), set_color=Mock(), step=present.clear,
            tc=SimpleNamespace(vehicle=SimpleNamespace(getIDList=lambda: present)),
            get_sim_info=lambda: SimpleNamespace(departed_vehicles_ids=[], arrived_vehicles_ids=[],
                                                 colliding_vehicles_ids=[]))
        _, rewards, dones, _, _, replay = env.step_once({'v': -3}, {'v': .2})
        self.assertEqual(rewards, {'v': 0.})
        self.assertTrue(dones['v'])
        self.assertEqual(replay['v'].shape, (98,))
        self.assertEqual(env.step_reward_components['v'],
                         dict(efficiency=0., risk=0., collision=0., total=0.))

    def test_reference_cr_uses_reported_vehicle_counts_and_entries_not_departures(self):
        metrics = PhysicalMetrics()
        for step, conflicts, entries in ((1, 2, 4), (2, 2, 6)):
            metrics.add(dict(step=step, pairs=[], collided=[], departed=[], arrived=[],
                             vehicles=0, speed_sum=0., groups=32, queue_sum=64., wait_sum=96.,
                             reference_conflicts=conflicts, intersection_entries=entries))
        result = metrics.summary()
        self.assertEqual(result['aql'], 2.)
        self.assertEqual(result['awt'], 3.)
        self.assertEqual(result['reference_cr_percent'], 40.)
        self.assertIsNone(result['collision_vehicle_fraction'])

    def test_revision_cannot_reuse_physical_reward_or_historical_checkpoint(self):
        protocol = json.loads((ROOT / 'plan/p5/protocol.json').read_text())
        changed = copy.deepcopy(protocol)
        changed['reward_version'] = 'physical-progress-v3'
        with self.assertRaisesRegex(ValueError, 'source reward'):
            validate_protocol(changed)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            directory = Path(tmp)
            (directory / 'result.json').write_text(json.dumps(dict(
                completed=True, variant='s0', protocol_version='original-v1',
                online_hyperparameters=protocol['online'], decision_steps=100000, sac_updates=5)))
            with patch.object(p5_worker, 'Env') as environment:
                with self.assertRaisesRegex(ValueError, 'metric/reward revision'):
                    p5_worker.evaluate(protocol, {}, 's0', 3000, directory, directory, 'cpu')
                environment.assert_not_called()

    def test_real_pipeline_has_efficiency_and_audited_curve_endpoint_without_s0_risk_loss(self):
        protocol = json.loads((ROOT / 'plan/p5/protocol.json').read_text())
        protocol['online'].update(decision_steps=40, episode_decisions=20, learning_starts=0)
        protocol['evaluation']['simulation_steps'] = 20
        scene = dict(scenario_id='synthetic', route_hashes=['synthetic'],
                     config='synthetic', network='synthetic', density='nominal')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, patch.object(p5_worker, 'Env', FakeEnv), \
                patch.object(p5_worker, 'SAC_countinuous', FakeAgent), redirect_stdout(StringIO()):
            directory = Path(tmp) / 'online/s0/11'
            make_directory(directory, new=True)
            p5_worker.train(protocol, scene, 's0', 11, directory, 'cpu')
            episodes, losses = training(directory)
            self.assertEqual(len(episodes), 2)
            self.assertTrue(all(row['efficiency_reward_sum'] == row['reward_sum'] for row in episodes))
            self.assertTrue(all(row.get('risk_loss') is None for row in losses))
            tested = Path(tmp) / 'synthetic-test'
            tested.mkdir()
            p5_worker.evaluate(protocol, scene, 's0', 3000, directory, tested, 'cpu')
            metrics = export(tested, Path(tmp) / 'synthetic-curve.csv')
            self.assertEqual(metrics['simulation_steps'], 20)
            self.assertEqual(metrics['reference_cr_percent'], 0.)
            self.assertEqual(json.loads((tested / 'result.json').read_text())['inference']['calls'], 0)
            figures = Path(tmp) / 'synthetic-figures'
            plot(['w/o risk predictor=' + str(directory)], ['w/o risk predictor=' + str(tested)], figures)
            self.assertTrue((figures / 'training/metrics.png').is_file())
            self.assertTrue((figures / 'test/metrics.svg').is_file())
            self.assertFalse((figures / 'training/risk-loss.png').exists())
            manifest = json.loads((figures / 'data-manifest.json').read_text())
            self.assertEqual(len(manifest['sources']), 2)

    def test_explicit_subset_freezes_only_requested_jobs_without_claiming_full_matrix(self):
        import run_experiments
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, redirect_stdout(StringIO()), \
                patch.object(sys, 'argv', ['run_experiments.py', '--variants', 'm1', 's0', 'b0', 'a_b',
                                          '--output-root', tmp]):
            self.assertEqual(run_experiments.main(), 0)
            run = next(Path(tmp).iterdir())
            jobs = json.loads((run / 'jobs.json').read_text())
            selection = json.loads((run / 'selection.json').read_text())
            self.assertEqual(sum(j['mode'] == 'train' for j in jobs), 12)
            self.assertEqual(sum(j['mode'] == 'evaluate' for j in jobs), 36)
            self.assertFalse(selection['complete_matrix'])
            from summarize_experiments import summarize
            with self.assertRaisesRegex(ValueError, 'selection'):
                summarize(run)  # A subset cannot be promoted to all seven.


if __name__ == '__main__':
    unittest.main()
