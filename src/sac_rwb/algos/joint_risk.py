"""Prior-aware shaping and delayed prequential diagnostics; no test fitting."""
from collections import deque
import math
import numpy as np
from algos.risk_optimization import RetainedRiskBuffer, corrected_probability


def prior_probability(score, prior):
    """Odds correction assuming stable class-conditionals, not calibrated truth."""
    if not 0 <= score <= 1 or not 0 < prior < 1:
        raise ValueError('Invalid score or prior')
    return corrected_probability(score, prior)


class JointRiskBuffer(RetainedRiskBuffer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import random
        self.calibration_rng = random.Random(kwargs.get('sampling_seed', 0) + 17)
        self.prequential = deque(maxlen=10000)
        self.natural_positives = 0
        self.diagnostic_totals = [0.] * 5

    @property
    def prevalence(self):
        return self.natural_positives / max(1, len(self.natural_window))

    @property
    def smoothed_prior(self):
        return (self.natural_positives+1)/(len(self.natural_window)+2)

    def record_scores(self, scores):
        super().record_scores(scores)
        prior = self.smoothed_prior
        for vehicle, score in scores.items():
            self.staged[vehicle].update(prior_at_prediction=prior,
                probability_estimate=prior_probability(float(score), prior))

    def _accumulate(self, row, sign):
        p, y, score = row
        values = (y, (p-y)**2, -y*math.log(max(p,1e-7))-(1-y)*math.log(max(1-p,1e-7)),
                  int(y and score >= .5), int(not y and score >= .5))
        for i, value in enumerate(values):
            self.diagnostic_totals[i] += sign*value

    def _write(self, row, label, reason, end_step):
        if label is not None and row.get('probability_estimate') is not None:
            if len(self.prequential) == self.prequential.maxlen:
                self._accumulate(self.prequential[0], -1)
            self.prequential.append((row['probability_estimate'], label, row['score']))
            self._accumulate(self.prequential[-1], 1)
        old = self.natural_window[0]['label'] if len(self.natural_window) == self.natural_window.maxlen else 0
        super()._write(row, label, reason, end_step)
        if label is not None and self.metadata['split'] == 'train':
            self.natural_positives += label-old
            pool = self.risk_active_buffer if label else self.active_buffer
            pool[-1]['event_group'] = (row.get('episode'), row.get('vehicle_id'), end_step)

    def sample(self, batch_size):
        if batch_size < 2 or batch_size % 2:
            raise ValueError('An even batch size >= 2 is required')
        if self.sampling_status(batch_size)['status'] != 'ready':
            return None, None, None, None
        # Sample collision events first to reduce overlapping-window dominance.
        groups = {}
        for row in self.risk_active_buffer:
            groups.setdefault(row['event_group'], []).append(row)
        half = batch_size//2
        events = list(groups.values())
        chosen = (self.sampling_rng.sample(events, half) if len(events) >= half
                  else self.sampling_rng.choices(events, k=half))
        positives = [self.sampling_rng.choice(event) for event in chosen]
        rows = self.sampling_rng.sample(list(self.active_buffer), half)+positives
        self.sampling_rng.shuffle(rows)
        return tuple(np.asarray([r[key] for r in rows], dtype=dtype) for key, dtype in
                     (('state_seq', np.float32), ('action_seq', np.float32),
                      ('valid_mask', np.bool_), ('label', np.float32)))

    def sample_natural(self, size):
        if len(self.natural_window) < size:
            return None
        indices = self.calibration_rng.sample(range(len(self.natural_window)), size)
        rows = [self.natural_window[i] for i in indices]
        return tuple(np.asarray([r[key] for r in rows], dtype=dtype) for key, dtype in
                     (('state_seq', np.float32), ('action_seq', np.float32),
                      ('valid_mask', np.bool_), ('label', np.float32)))

    def diagnostics(self):
        n = len(self.prequential)
        if not n:
            return dict(resolved=0)
        positives, brier, log_loss, tp, fp = self.diagnostic_totals
        negatives = n-positives
        return dict(resolved=n, positives=positives, negatives=negatives,
                    balanced_score_precision=tp/(tp+fp) if tp+fp else None,
            brier=brier/n, log_loss=log_loss/n,
            balanced_score_recall=tp/positives if positives else None,
            balanced_score_false_alarm=fp/negatives if negatives else None)
