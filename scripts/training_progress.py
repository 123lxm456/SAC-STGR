"""Human-readable progress and atomic status snapshots, independent of learning."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time


class TrainingProgress:
    def __init__(self, output, total_steps, step_interval=100, time_interval=30, clock=None):
        if total_steps <= 0 or step_interval <= 0 or time_interval <= 0:
            raise ValueError('Progress budgets and intervals must be positive')
        self.path = Path(output) / 'progress.json'
        self.clock = clock or time.monotonic
        self.started = self.clock()
        self.last_time = self.started
        self.last_step = 0
        self.step_interval = step_interval
        self.time_interval = time_interval
        self.state = dict(phase='initializing', decision_steps=0, total_steps=total_steps,
                          sac_updates=0, ppo_updates=0, risk_updates=0, episode=0, simulation_step=0)

    def __enter__(self):
        self.stage('initializing', 'Initializing M1/comparison model and replay buffer')
        return self

    def __exit__(self, kind, error, traceback):
        if error is not None:
            try:
                self.stage('interrupted' if issubclass(kind, KeyboardInterrupt) else 'failed',
                           '{}: {}'.format(kind.__name__, error), error=str(error))
            except OSError as status_error:
                print('Could not save failure status: {}'.format(status_error), file=sys.stderr, flush=True)
        return False

    def _save(self):
        elapsed = max(0.0, self.clock() - self.started)
        steps, total = self.state['decision_steps'], self.state['total_steps']
        self.state.update(updated_at=datetime.now(timezone.utc).isoformat(),
                          elapsed_seconds=elapsed, percent=100.0 * steps / total,
                          eta_seconds=elapsed / steps * (total - steps) if steps else None)
        # A reader observes the complete old or new snapshot, never half a JSON.
        temporary = self.path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(self.state, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(self.path)
        self.last_time = self.clock()
        self.last_step = steps

    def stage(self, phase, message, **fields):
        self.state.update(fields, phase=phase, message=message)
        self._save()
        print('[{}] {}'.format(phase, message), flush=True)

    def update(self, steps, **fields):
        if not self.state['decision_steps'] <= steps <= self.state['total_steps']:
            raise ValueError('Decision progress must be monotonic and within budget')
        self.state.update(fields, decision_steps=steps, phase='training', message='Training decisions advancing')
        if (steps != 1 and steps != self.state['total_steps']
                and steps // self.step_interval <= self.last_step // self.step_interval
                and self.clock() - self.last_time < self.time_interval):
            return
        self._save()
        print('[progress] {decision_steps}/{total_steps} ({percent:.1f}%) '
              'episode={episode} sim_step={simulation_step} SAC_updates={sac_updates} '
              'PPO_updates={ppo_updates} '
              'risk_updates={risk_updates} elapsed={elapsed_seconds:.0f}s '
              'ETA~{eta_seconds:.0f}s'.format(**self.state), flush=True)

    def complete(self):
        if self.state['decision_steps'] != self.state['total_steps']:
            raise RuntimeError('Cannot mark incomplete training as completed')
        self.stage('completed', 'Final checkpoints and result.json saved')
