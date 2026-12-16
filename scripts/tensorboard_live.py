"""Mirror existing training JSON logs into TensorBoard without restarting SAC."""
import argparse
from datetime import datetime, timezone
import json
import math
from numbers import Real
from pathlib import Path
import time


class ScalarWriter:
    """TensorBoard events directly; mirroring does not need a GPU or PyTorch."""
    def __init__(self, directory):
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        self.writer = EventFileWriter(str(directory))

    def add_scalar(self, tag, value, step):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        self.writer.add_event(Event(wall_time=time.time(), step=step,
                                    summary=Summary(value=[Summary.Value(tag=tag, simple_value=float(value))])))

    def flush(self):
        self.writer.flush()

    def close(self):
        self.writer.close()


def log_training(writer, row):
    step = row['decision_steps']
    for key in ('sac_updates', 'risk_updates', 'risk_prevalence', 'risk_weight', 'risk_loss'):
        if row.get(key) is not None:
            writer.add_scalar('training/' + key, row[key], step)
    for key, value in row.get('losses', {}).items():
        if key != 'updates' and value is not None:
            writer.add_scalar('loss/' + key, value, step)
    # These are training-batch / sampler diagnostics, not held-out validation
    # scores or calibrated collision probabilities. Missing w/o risk predictor fields stay absent.
    for group, field in (('training_batch', 'risk_batch_diagnostics'),
                         ('prequential', 'risk_prequential'),
                         ('sampling', 'risk_update_status')):
        for key, value in (row.get(field) or {}).items():
            if isinstance(value, Real) and math.isfinite(value):
                writer.add_scalar('risk_diagnostics/' + group + '/' + key, value, step)
    for key in ('risk_reward_input_mean', 'reward_risk_weight'):
        value = row.get(key)
        if isinstance(value, Real) and math.isfinite(value):
            writer.add_scalar('risk_diagnostics/' + key, value, step)


def log_episode(writer, row, episode):
    for key in ('reference_cr_percent', 'collision_events_per_1000_departed', 'aql', 'awt', 'mean_speed',
                'arrived', 'collision_pair_events', 'departed', 'simulation_steps'):
        if row.get(key) is not None:
            writer.add_scalar('episode/' + key, row[key], episode)
    if row.get('risk_loss_count', 0) > 0 and row.get('risk_loss_mean') is not None:
        writer.add_scalar('episode/risk_loss_mean', row['risk_loss_mean'], episode)
        writer.add_scalar('episode/risk_loss_count', row['risk_loss_count'], episode)


def log_reward(writer, row):
    if row.get('risk_reward_sum') is not None:
        common = row['reward_sum'] - row['risk_reward_sum']
        writer.add_scalar('reward/common_base_sum', common, row['episode'])
        if row.get('reward_count'):
            writer.add_scalar('reward/common_base_mean', common / row['reward_count'], row['episode'])
    for key in ('reward_sum', 'reward_mean', 'reward_count',
                'efficiency_reward_sum', 'efficiency_reward_mean', 'efficiency_reward_count',
                'risk_reward_sum', 'risk_reward_mean', 'collision_reward_sum', 'collision_reward_mean'):
        if row.get(key) is not None:
            writer.add_scalar('reward/' + key, row[key], row['episode'])
            writer.add_scalar('reward_by_decision/' + key, row[key], row['decision_steps'])


class LogMirror:
    def __init__(self, model_dir, writer):
        self.model_dir = Path(model_dir)
        self.writer = writer
        self.offset = 0
        self.episodes = set()
        self.reward_episodes = set()
        self.risk_rows = []
        self.reward_boundaries = {}
        self.risk_epochs = set()

    def _read_training(self):
        path = self.model_dir / 'training.jsonl'
        if path.exists():
            with path.open('rb') as stream:
                stream.seek(self.offset)
                while True:
                    line = stream.readline()
                    # Leave partial writes for the next poll.
                    if not line or not line.endswith(b'\n'):
                        break
                    row = json.loads(line.decode('utf-8'))
                    log_training(self.writer, row)
                    if row.get('risk_loss') is not None:
                        self.risk_rows.append((row['decision_steps'], row['risk_loss']))
                    self.offset = stream.tell()

    def poll(self):
        self._read_training()
        # Each file covers one reset segment. Use episode index, not an invented
        # global simulation-step axis or an average over repeated vehicle IDs.
        for path in sorted(self.model_dir.glob('metrics-episode-*.json')):
            if path.name in self.episodes:
                continue
            try:
                row = json.loads(path.read_text(encoding='utf-8'))
            except json.JSONDecodeError:
                continue  # Writer may still be writing this episode summary.
            episode = int(path.stem.rsplit('-', 1)[1]) + 1
            log_episode(self.writer, row, episode)
            self.episodes.add(path.name)
        for path in sorted(self.model_dir.glob('reward-episode-*.json')):
            if path.name in self.reward_episodes:
                continue
            try:
                row = json.loads(path.read_text(encoding='utf-8'))
            except json.JSONDecodeError:
                continue
            log_reward(self.writer, row)
            self.reward_boundaries[row['episode']] = row['decision_steps']
            self.reward_episodes.add(path.name)
        # The worker flushes telemetry before writing the completed reward
        # summary. A summary may appear after our first telemetry read in this
        # same poll, so drain again before marking its epoch permanently done.
        self._read_training()
        # Complete reward summaries establish actual variable-length epoch
        # boundaries, including for historical telemetry without epoch fields.
        # Do not emit any loss when no actual update was measured.
        start = 0
        for epoch in sorted(self.reward_boundaries):
            if epoch > 1 and epoch - 1 not in self.reward_boundaries:
                break
            end = self.reward_boundaries[epoch]
            if epoch not in self.risk_epochs:
                values = [value for step, value in self.risk_rows if start < step <= end]
                if values:
                    self.writer.add_scalar('episode/risk_loss_mean', sum(values) / len(values), epoch)
                    self.writer.add_scalar('episode/risk_loss_count', len(values), epoch)
                self.risk_epochs.add(epoch)
            start = end
        self.writer.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='The exact run directory printed by run_candidate.py')
    parser.add_argument('--variant', default='m1')
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--poll-seconds', type=float, default=2.0)
    parser.add_argument('--once', action='store_true', help='Export existing logs and exit')
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    run = args.run_dir.resolve(strict=True)
    model_dir = run / 'online' / args.variant / str(args.seed)
    if not model_dir.is_dir():
        parser.error('Model directory does not exist yet: ' + str(model_dir))
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    events = run / 'tensorboard' / (args.variant + '-' + str(args.seed)) / timestamp
    events.mkdir(parents=True, exist_ok=False)
    writer = ScalarWriter(events)
    mirror = LogMirror(model_dir, writer)
    print('TensorBoard logdir: {}'.format(run / 'tensorboard'), flush=True)
    print('Raw loss x-axis: decision steps; episode/risk_loss_mean and episode metrics: Epoch. '
          'Epoch means use measured losses and actual reward-summary boundaries.', flush=True)
    try:
        while True:
            mirror.poll()
            if args.once or (run / 'exitcode').exists():
                break
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        pass
    finally:
        writer.close()


if __name__ == '__main__':
    main()
