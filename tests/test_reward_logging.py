"""Measured reward decompositions survive step, episode and TensorBoard logs."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from reward_logging import RewardRecorder, reward_components


class RewardLoggingTests(unittest.TestCase):
    def test_components_and_episode_reset_use_exact_measured_denominators(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / 'rewards.jsonl'
            recorder = RewardRecorder(path)
            before = recorder.summary()
            components = {'v@control': dict(efficiency=.25, risk=-.75, collision=-10., total=-10.5),
                          'w': dict(efficiency=-1., risk=0., collision=0., total=-1.)}
            rewards = {'v@control': -10.5, 'w': -1.}
            env = SimpleNamespace(step_reward_components=components)
            recorder.record(rewards, 1, 1, reward_components(env, rewards))
            episode = recorder.episode_summary(before, 1, 1)
            self.assertEqual(episode['reward_sum'], -11.5)
            self.assertEqual(episode['efficiency_reward_sum'], -.75)
            self.assertEqual(episode['efficiency_reward_count'], 2)
            self.assertEqual(episode['efficiency_reward_mean'], -.375)
            before = recorder.summary()
            recorder.record({'v': .5}, 2, 2,
                            {'v': dict(efficiency=.5, risk=0., collision=0., total=.5)})
            episode = recorder.episode_summary(before, 2, 2)
            self.assertEqual(episode['efficiency_reward_sum'], .5)
            self.assertEqual(episode['efficiency_reward_count'], 1)
            recorder.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[0]['risk_reward_sum'], -.75)
            self.assertEqual(rows[0]['collision_reward_sum'], -10.)

    def test_unavailable_components_are_omitted_without_zero_fill(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / 'rewards.jsonl'
            recorder = RewardRecorder(path)
            before = recorder.summary()
            self.assertIsNone(reward_components(SimpleNamespace(), {'v': -.5}))
            recorder.record({'v': -.5}, 1, 1)
            self.assertNotIn('efficiency_reward_sum', recorder.summary())
            self.assertNotIn('efficiency_reward_sum', recorder.episode_summary(before, 1, 1))
            recorder.close()
            self.assertNotIn('efficiency_reward_sum', json.loads(path.read_text()))

    def test_stale_nonfinite_and_inconsistent_components_fail_before_recording(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            recorder = RewardRecorder(Path(tmp) / 'rewards.jsonl')
            try:
                with self.assertRaisesRegex(ValueError, 'IDs'):
                    reward_components(SimpleNamespace(step_reward_components={'old': {}}), {'v': 0.})
                for components in (
                        {'old': dict(efficiency=0., risk=0., collision=0., total=0.)},
                        {'v': dict(efficiency=float('nan'), risk=0., collision=0., total=0.)},
                        {'v': dict(efficiency=1., risk=0., collision=0., total=0.)},
                        {'v': dict(efficiency=0., risk=0., collision=0., total=1.)}):
                    with self.assertRaises(ValueError):
                        recorder.record({'v': 0.}, 1, 1, components)
                self.assertEqual(recorder.summary()['reward_count'], 0)
            finally:
                recorder.close()


if __name__ == '__main__':
    unittest.main()
