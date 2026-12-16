"""Epoch alignment uses measured boundaries and never fabricates risk losses."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from plot_run_metrics import risk_loss_epochs, render
from tensorboard_live import log_episode, log_training, LogMirror
import tensorboard_live


class RecordingWriter:
    def __init__(self):
        self.values = []
    def add_scalar(self, tag, value, step):
        self.values.append((tag, value, step))
    def flush(self):
        pass


class MetricEpochAlignmentTests(unittest.TestCase):
    def test_actual_nonuniform_boundaries_and_absent_epoch(self):
        episodes = [dict(episode=i + 1, decision_steps=end)
                    for i, end in enumerate([100, 250, 400])]
        losses = [dict(decision_steps=90, risk_loss=.2),
                  dict(decision_steps=100, risk_loss=.4),
                  dict(decision_steps=110, risk_loss=None),
                  dict(decision_steps=300, risk_loss=.1, epoch=3)]
        curve, measured = risk_loss_epochs(episodes, losses)
        self.assertAlmostEqual(curve[0]['risk_loss'], .3)
        self.assertEqual(curve[0]['risk_loss_count'], 2)
        self.assertIsNone(curve[1]['risk_loss'])
        self.assertEqual(curve[1]['risk_loss_count'], 0)
        self.assertEqual(curve[2]['risk_loss'], .1)
        self.assertEqual([r['epoch'] for r in measured], [1, 1, 3])
        self.assertEqual([r['decision_steps'] for r in measured], [90, 100, 300])

    def test_wrong_epoch_and_uncovered_update_are_rejected(self):
        episodes = [dict(episode=1, decision_steps=100)]
        with self.assertRaisesRegex(ValueError, 'epoch disagrees'):
            risk_loss_epochs(episodes, [dict(decision_steps=90, risk_loss=.2, epoch=2)])
        with self.assertRaisesRegex(ValueError, 'decision steps'):
            risk_loss_epochs(episodes, [dict(decision_steps=101, risk_loss=.2)])
        with self.assertRaisesRegex(ValueError, 'Contiguous'):
            risk_loss_epochs([dict(episode=2, decision_steps=100)], [])

    def test_s0_remains_missing_and_risk_scalar_requires_positive_count(self):
        episodes = [dict(episode=1, decision_steps=100)]
        curve, measured = risk_loss_epochs(episodes, [dict(decision_steps=90, risk_loss=None)])
        self.assertIsNone(curve[0]['risk_loss'])
        self.assertEqual(measured, [])
        writer = RecordingWriter()
        log_training(writer, dict(decision_steps=90, epoch=1, risk_loss=None))
        log_episode(writer, dict(aql=.1, awt=.2, reference_cr_percent=0,
                                risk_loss_mean=0, risk_loss_count=0), 1)
        self.assertFalse(any('risk_loss' in tag for tag, _, _ in writer.values))
        log_episode(writer, dict(risk_loss_mean=.25, risk_loss_count=4), 2)
        self.assertIn(('episode/risk_loss_mean', .25, 2), writer.values)
        self.assertIn(('episode/risk_loss_count', 4, 2), writer.values)

    def test_render_keeps_epoch_gaps_in_the_plotted_line(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        captured = []
        original_close = plt.close
        def inspect(fig):
            if hasattr(fig, 'axes'):
                axis = fig.axes[0]
                captured.append((axis.get_xlabel(), axis.lines[0].get_ydata().copy()))
            original_close(fig)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, patch.object(plt, 'close', side_effect=inspect):
            render([('M1', [dict(epoch=1, risk_loss=.2), dict(epoch=2, risk_loss=None),
                             dict(epoch=3, risk_loss=.1)])], [('risk_loss', 'Risk Model Loss')],
                   'epoch', Path(tmp) / 'risk', 'Measured epochs')
        self.assertEqual(captured[-1][0], 'Epoch')
        self.assertTrue(np.isnan(captured[-1][1][1]))

    def test_method_colors_do_not_shift_when_s0_is_absent_from_loss_panel(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        captured = []
        original_close = plt.close
        def inspect(fig):
            if hasattr(fig, 'axes'):
                captured.append({line.get_label(): line.get_color() for line in fig.axes[0].lines})
            original_close(fig)
        rows = [dict(epoch=1, risk_loss=.2), dict(epoch=2, risk_loss=.1)]
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, patch.object(plt, 'close', side_effect=inspect):
            render([(name, rows) for name in ['M1', 'w/o risk predictor', 'w/o spatial interaction', 'w/o biased attention', 'custom-method']],
                   [('risk_loss', 'Measured loss')], 'epoch', Path(tmp) / 'all', 'All methods')
            render([(name, rows) for name in ['custom-method', 'w/o biased attention', 'w/o spatial interaction', 'M1']],
                   [('risk_loss', 'Measured loss')], 'epoch', Path(tmp) / 'risk', 'Risk methods')
        with_s0, without_s0 = captured[-2:]
        for name in ['M1', 'w/o spatial interaction', 'w/o biased attention', 'custom-method']:
            self.assertEqual(with_s0[name], without_s0[name])
        self.assertEqual(with_s0['M1'], '#0077BB')
        self.assertEqual(with_s0['w/o risk predictor'], '#EE7733')
        self.assertEqual(with_s0['w/o spatial interaction'], '#009988')
        self.assertEqual(with_s0['w/o biased attention'], '#CC3311')

    def test_same_poll_summary_race_reads_final_telemetry_before_epoch_completion(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            directory = Path(tmp)
            telemetry = directory / 'training.jsonl'
            telemetry.write_text(json.dumps(dict(decision_steps=80, risk_loss=.2)) + '\n')
            (directory / 'reward-episode-0000.json').write_text(
                json.dumps(dict(episode=1, decision_steps=100, reward_sum=1.)))
            writer = RecordingWriter()
            mirror = LogMirror(directory, writer)
            original_log_reward = tensorboard_live.log_reward
            def finish_epoch_after_initial_telemetry_read(writer, row):
                with telemetry.open('a') as stream:
                    stream.write(json.dumps(dict(decision_steps=100, risk_loss=.4)) + '\n')
                original_log_reward(writer, row)
            with patch.object(tensorboard_live, 'log_reward', side_effect=finish_epoch_after_initial_telemetry_read):
                mirror.poll()
            mirror.poll()
            mean_values = [(value, epoch) for tag, value, epoch in writer.values
                           if tag == 'episode/risk_loss_mean']
            self.assertEqual(len(mean_values), 1)
            self.assertAlmostEqual(mean_values[0][0], .3)
            self.assertIn(('episode/risk_loss_count', 2, 1), writer.values)
            self.assertEqual(len([tag for tag, _, _ in writer.values if tag == 'training/risk_loss']), 2)

    def test_risk_diagnostics_are_training_tags_and_s0_missing_values_stay_absent(self):
        writer = RecordingWriter()
        row = dict(decision_steps=120, risk_batch_diagnostics=dict(
            positive_loss=.8, negative_loss=.2, positive_score_mean=.6, negative_score_mean=.1,
            positive_recall_at_half=.75, negative_false_alarm_at_half=.125),
            risk_update_status=dict(negative_pool=100, positive_pool=8, natural_window_size=100,
                                    natural_prevalence=.02, status='ready'),
            risk_reward_input_mean=.3, reward_risk_weight=.5)
        log_training(writer, row)
        tags = {tag for tag, _, _ in writer.values}
        self.assertIn('risk_diagnostics/training_batch/positive_loss', tags)
        self.assertIn('risk_diagnostics/training_batch/negative_false_alarm_at_half', tags)
        self.assertIn('risk_diagnostics/sampling/natural_prevalence', tags)
        self.assertIn('risk_diagnostics/sampling/positive_pool', tags)
        self.assertIn('risk_diagnostics/risk_reward_input_mean', tags)
        self.assertIn('risk_diagnostics/reward_risk_weight', tags)
        self.assertNotIn('risk_diagnostics/sampling/status', tags)
        self.assertTrue(all(step == 120 for _, _, step in writer.values))
        absent = RecordingWriter()
        log_training(absent, dict(decision_steps=120, risk_batch_diagnostics=None,
                                 risk_update_status=None, risk_reward_input_mean=None, reward_risk_weight=None))
        self.assertFalse(any(tag.startswith('risk_diagnostics/') for tag, _, _ in absent.values))

    def test_mirror_backfills_historical_epoch_means_from_real_reward_endpoints(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            directory = Path(tmp)
            rows = [dict(decision_steps=80, risk_loss=.2),
                    dict(decision_steps=100, risk_loss=.4),
                    dict(decision_steps=150, risk_loss=None),
                    dict(decision_steps=260, risk_loss=.1)]
            (directory / 'training.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            writer = RecordingWriter()
            mirror = LogMirror(directory, writer)
            mirror.poll()
            self.assertFalse(any(tag == 'episode/risk_loss_mean' for tag, _, _ in writer.values))
            for i, end in enumerate([100, 250, 400], 1):
                (directory / ('reward-episode-%04d.json' % (i - 1))).write_text(
                    json.dumps(dict(episode=i, decision_steps=end, reward_sum=1.)))
            mirror.poll()
            mirror.poll()
            values = [(value, epoch) for tag, value, epoch in writer.values if tag == 'episode/risk_loss_mean']
            self.assertEqual([e for _, e in values], [1, 3])
            self.assertAlmostEqual(values[0][0], .3)
            self.assertAlmostEqual(values[1][0], .1)


if __name__ == '__main__':
    unittest.main()
