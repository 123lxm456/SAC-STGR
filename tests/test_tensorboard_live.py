"""Check live conversion against real TensorBoard event files."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import struct

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from tensorboard_live import LogMirror, ScalarWriter


class TensorBoardTests(unittest.TestCase):
    def test_incremental_logs_partial_writes_nulls_and_episode_axes(self):
        from tensorboard.compat.proto.event_pb2 import Event
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            model = Path(tmp) / 'model'
            model.mkdir()
            events = Path(tmp) / 'events'
            writer = ScalarWriter(events)
            mirror = LogMirror(model, writer)
            row = dict(decision_steps=2000, risk_updates=0, risk_weight=0,
                       risk_loss=None, losses=dict(q_loss=2.5, alpha_loss=None, updates=5))
            path = model / 'training.jsonl'
            path.write_bytes(json.dumps(row).encode())
            mirror.poll()
            self.assertEqual(mirror.offset, 0)
            with path.open('ab') as stream:
                stream.write(b'\n')
            episode = model / 'metrics-episode-0000.json'
            episode.write_text('{', encoding='utf-8')
            mirror.poll()
            self.assertFalse(mirror.episodes)
            episode.write_text(json.dumps(dict(aql=.5, awt=10, mean_speed=2,
                                               arrived=8, collision_events_per_1000_departed=None)), encoding='utf-8')
            mirror.poll()
            mirror.poll()  # No duplicated events on repeated polls.
            (model / 'reward-episode-0000.json').write_text(json.dumps(dict(
                episode=1, decision_steps=1000, reward_sum=-20., reward_mean=-.5, reward_count=40,
                efficiency_reward_sum=-10., efficiency_reward_mean=-.25, efficiency_reward_count=40)))
            mirror.poll()
            mirror.poll()
            writer.close()
            scalars = {}
            for path in events.glob('events.out.tfevents.*'):
                with path.open('rb') as stream:
                    while True:
                        size = stream.read(8)
                        if not size:
                            break
                        length = struct.unpack('<Q', size)[0]
                        self.assertEqual(len(stream.read(4)), 4)  # Length CRC.
                        payload = stream.read(length)
                        self.assertEqual(len(payload), length)
                        self.assertEqual(len(stream.read(4)), 4)  # Payload CRC.
                        event = Event.FromString(payload)
                        for value in event.summary.value:
                            scalars.setdefault(value.tag, []).append((event.step, value.simple_value))
            self.assertEqual(scalars['loss/q_loss'], [(2000, 2.5)])
            self.assertEqual(scalars['episode/aql'], [(1, .5)])
            self.assertEqual(scalars['reward/reward_sum'], [(1, -20.)])
            self.assertEqual(scalars['reward_by_decision/reward_mean'], [(1000, -.5)])
            self.assertEqual(scalars['reward/efficiency_reward_sum'], [(1, -10.)])
            self.assertEqual(scalars['reward_by_decision/efficiency_reward_mean'], [(1000, -.25)])
            self.assertNotIn('training/risk_loss', scalars)
            self.assertNotIn('episode/collision_events_per_1000_departed', scalars)
