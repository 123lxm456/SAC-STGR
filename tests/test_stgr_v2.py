"""Offline invariants. No simulator, optimization steps or checkpoint loading."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src/sac_rwb')]

import numpy as np
import stgr_v2
from algos.p5_metrics import junction_entries
from algos.transition_credit import CollisionCredit, training_epoch
from algos.joint_risk import JointRiskBuffer
from reward_logging import RewardRecorder


class V2Tests(unittest.TestCase):
    def test_entry_identity(self):
        previous = set()
        for positions, expected in [([('left', 0)], 1), ([('left', 4)], 0),
                                    ([('straight', 7)], 0), ([], 0),
                                    ([('left', 1), ('straight', 1)], 1)]:
            groups = {'left': [], 'straight': []}
            for group, x in positions:
                groups[group].append(SimpleNamespace(id='car', position=x))
            entries, previous = junction_entries({'j': groups}, previous)
            self.assertEqual(sum(map(len, entries['j'].values())), expected)
        entries, _ = junction_entries({'other': groups}, previous)
        self.assertEqual(sum(map(len, entries['other'].values())), 1)

    def test_delayed_event_and_journal(self):
        credit = CollisionCredit()
        order = []
        with tempfile.TemporaryDirectory() as tmp:
            log = RewardRecorder(Path(tmp) / 'log')
            try:
                for t in range(3):
                    costs = credit.stage(t, {'car@a': 'car'})
                    credit.observe(t + 1, [], [], {'car'})
                    def record(values, parts, index=t):
                        order.append((index, values['car@a']))
                        log.record(values, index + 1, 1, parts)
                    parts = {'car@a': dict(efficiency=-.5, risk=-.1, collision=0., total=-.6)}
                    credit.enqueue(t, costs, parts, record)
                credit.observe(4, ['car'], [], set())
                credit.observe(5, ['car'], [], set())
                self.assertFalse(order)
                credit.flush(12, final=True)
                self.assertEqual([i for i, _ in order], [0, 1, 2])
                self.assertGreater(order[0][1], order[2][1])
                self.assertAlmostEqual(log.summary()['reward_sum'], -11.8)
                self.assertAlmostEqual(log.summary()['collision_reward_sum'], -10.)
            finally:
                log.close()

    def test_boundary_and_termination(self):
        for end, expected in [(10, -10), (11, 0)]:
            credit = CollisionCredit()
            costs = credit.stage(0, {'v': 'v'})
            for step in range(1, end + 1):
                credit.observe(step, ['v'] if step == end else [], [], {'v'})
            self.assertEqual(costs['v'], expected)
        credit = CollisionCredit()
        costs = credit.stage(0, {'a': 'a', 'b': 'b', 'c': 'c'})
        credit.observe(1, [], ['a'], {'c'})
        credit.flush(1, final=True)
        credit.observe(2, ['a', 'b', 'c'], [], set())
        self.assertEqual(sum(costs.values()), 0)
        self.assertEqual(credit.stats['censored_missing'], 1)
        self.assertEqual(credit.stats['censored_boundary'], 1)

    def test_immediate_replacement(self):
        credit = CollisionCredit()
        costs = credit.stage(0, {'x': 'x'})
        credit.observe(1, ['x'], ['x'], set())
        result = {}
        credit.enqueue(0, costs, {'x': dict(efficiency=0, risk=0, collision=-10, total=-10)},
                       lambda values, parts: result.update(values))
        credit.flush(1, final=True)
        self.assertEqual(result, {'x': -10})

    def test_passive_context_and_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = JointRiskBuffer(Path(tmp) / 'risk', dict(split='train', scenario_id='a',
                                  seed=11, run_id='v2', passive_distance=90, missing_action=-6.))
            try:
                groups = tuple(range(8))
                env = SimpleNamespace(
                    rl_vehicles=[SimpleNamespace(id='v', road_id='e', speed=5)],
                    map=SimpleNamespace(check_veh_location_to_control=lambda v: True,
                                        get_veh_moving_direction=lambda v: ('j', 'left')),
                    get_distance_to_intersection=lambda v: 50, control_distance=30,
                    junction_list=['j'], rotated_keywords_order=lambda v: groups,
                    compute_max_len_of_control_queue=lambda j: 1, max_wait_time=200, max_speed=10,
                    get_queue_len=lambda *a: 1, get_avg_wait_time=lambda *a: 0,
                    inner_lane_occmap={'j': [[0]*10]*8}, norm_value=lambda a, *args: a)
                for step in range(1, 5):
                    buf.observe_approaches(env, step, {'v'}, 90)
                self.assertFalse(buf.staged)
                buf.set_vehicle_route('v', ['a'])
                buf.add('v', np.zeros(98), [1.], ('v', 'j', groups), 5)
                row = buf.staged['v']
                self.assertEqual(row['valid_mask'].sum(), 5)
                np.testing.assert_array_equal(row['action_seq'][-5:, 0], [-6]*4 + [1])
                buf.record_scores({'v': .7})
                buf.confirm_action('v', 1., 5)
                buf.observe(6, [], ['v'], set())
                self.assertEqual(buf.sample_natural(1)[3].tolist(), [0])
                self.assertIsNone(buf.sample_natural(2))
                buf.observe_approaches(env, 6, {'v'}, 90)
                buf.observe(7, [], [], {'v'})
                buf.add('v', np.zeros(98), [0.], ('v', 'other', groups), 7)
                self.assertEqual(buf.staged['v']['valid_mask'].sum(), 1)
                buf.start_episode(1)
                self.assertFalse(buf.approaches)
            finally:
                buf.close()
            from algos.p4_data import read_dataset
            _, rows, _ = read_dataset(Path(tmp) / 'risk')
            self.assertEqual(len(rows), 1)

    def test_corrected_probability(self):
        import torch
        from algos.risk_optimization import corrected_probability
        scores = torch.tensor([0., .5, 1.], requires_grad=True)
        probabilities = corrected_probability(scores, .004)
        np.testing.assert_allclose(probabilities.detach().numpy(), [0., .004, 1.])
        gradient, = torch.autograd.grad(probabilities.sum(), scores)
        self.assertTrue(torch.isfinite(gradient).all() and (gradient > 0).all())
        with self.assertRaises(ValueError):
            corrected_probability(scores, 0.)

    def test_phase_matrix(self):
        from stgr_v2_batch import matrix, destination
        p = stgr_v2.protocol()
        outputs = set()
        for phase, count in [('train', 18), ('validation', 63), ('test', 63)]:
            jobs = list(matrix(p, phase))
            self.assertEqual(len(set(jobs)), count)
            self.assertEqual(len(jobs), count)
            self.assertEqual(any(job[0] == 'fcfs' for job in jobs), phase != 'train')
            outputs.update(destination(ROOT, phase, *job) for job in jobs)
        self.assertEqual(len(outputs), 144)

    def test_evaluation_requires_training_only(self):
        import stgr_v2_batch as batch
        from unittest.mock import patch
        plan = {'protocol': stgr_v2.protocol()}
        for phase in ('test', 'validation'):
            with patch.object(sys, 'argv', ['batch', 'stgr-v2-fixture', phase]), \
                    patch.object(batch, 'verify', return_value=plan), \
                    patch.object(batch, 'audit_phase') as audit, \
                    patch.object(batch, 'matrix', return_value=[]), \
                    patch.object(batch.subprocess, 'run') as worker:
                batch.main()
                self.assertEqual([c[0][2] for c in audit.call_args_list], ['train', phase])
                audit.side_effect = ValueError('incomplete training')
                with self.assertRaisesRegex(ValueError, 'incomplete training'):
                    batch.main()
                worker.assert_not_called()

    def test_py37_xml_api(self):
        from unittest.mock import patch
        raw = b'<routes><vehicle id="v" depart="0"><route edges="x"/></vehicle></routes>'
        with patch.object(ET, 'tostring', side_effect=AssertionError('Avoid Python 3.8 API')):
            root = ET.fromstring(stgr_v2.training_routes(raw, 1200, 2))
        self.assertEqual([x.get('depart') for x in root], ['2400.000', '2400.500'])

    def test_reject_cross_run_and_incomplete_curves(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p = dict(stgr_v2.protocol(), run_binding='first')
            scene = dict(scenario_id='a', evaluation_steps=2)
            plan = dict(protocol=p, scenarios={'validation-flow-0': scene})
            result = dict(completed=True, variant='fcfs', protocol_sha256=stgr_v2.canonical_hash(p),
                          metric_schema=p['metric_schema'], implementation_revision=p['implementation_revision'],
                          evaluation_seed=11, density='flow-0', scenario_id='a', metrics=dict(simulation_steps=2))
            (out / 'physical.jsonl').write_bytes(b'fixture')
            result.update(physical_file='physical.jsonl',
                          physical_storage_sha256=stgr_v2.sha(out / 'physical.jsonl'))
            stgr_v2.atomic_json(out / 'result.json', result)
            curve = out / 'test-curves.csv'
            curve.write_bytes(b'simulation_steps\n1\n2\n')
            args = (plan, 'validation', 'fcfs', 11, 'flow-0', out)
            self.assertEqual(stgr_v2.check_result(*args), result)
            p['run_binding'] = 'other'
            with self.assertRaises(ValueError):
                stgr_v2.check_result(*args)
            p['run_binding'] = 'first'
            curve.write_bytes(b'simulation_steps\n1\n')
            with self.assertRaises(ValueError):
                stgr_v2.check_result(*args)

    def test_schedule_and_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'plan'
            stgr_v2.prepare(run)
            plan = stgr_v2.verify(run)
            self.assertEqual(len(plan['protocol']['experiments']), 7)
            self.assertNotEqual(stgr_v2.binding(run.parent / 'other', plan),
                                plan['protocol']['run_binding'])
            train = plan['scenarios']['train']
            schedule = train['train_schedule']
            self.assertEqual(len(schedule), 200)
            self.assertEqual(len({s['scenario_id'] for s in schedule[:9]}), 9)
            original = ET.parse(str(run / 'scenarios/train/routes.xml')).findall('vehicle')
            edges = {v.find('route').get('edges') for v in original}
            for item in schedule[:9]:
                path = Path(item['config']).with_name('routes.xml')
                vehicles = ET.parse(str(path)).findall('vehicle')
                self.assertEqual(len(vehicles), len(original) * item['copies'])
                self.assertEqual({v.find('route').get('edges') for v in vehicles}, edges)
                starts = [float(v.get('depart')) for v in vehicles]
                self.assertEqual(sorted(starts), starts)
            env = SimpleNamespace(config={}, sumo_interface=SimpleNamespace(generate_sumo=lambda: []))
            training_epoch(env, train, 22, 11)
            self.assertEqual(env.cfg, schedule[22]['config'])
            self.assertEqual(env.sumo_interface.seed, 11 + 22 * 1009)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                stgr_v2.verify(run)
            with self.assertRaises(FileExistsError):
                stgr_v2.prepare(run)
