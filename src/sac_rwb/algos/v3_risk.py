"""V3-only predictors. Raw histories retain the V2 storage schema."""
import math
import numpy as np
import torch
from torch import nn
from algos.ablation_models import AdaptedRWB
from algos.original_models import OriginalRiskPredictor
from algos.joint_risk import JointRiskBuffer, prior_probability


def action_fields(states, actions, mask):
    # Only passive approach frames use -6. Padding has neither value nor flag.
    missing = actions[..., 0].eq(-6) & mask
    present = mask & ~missing
    invalid = (missing & ~(states[..., 0] >= 1)) | (present & ~(actions[..., 0].abs() <= 3))
    if bool((invalid.any(dim=1) | ~present[:, -1]).any()):
        raise ValueError('Invalid passive frame or candidate acceleration')
    value = torch.where(present, actions[..., 0], torch.zeros_like(actions[..., 0]))
    # Both V2 encoders divide every action input by 3 exactly once.
    return torch.stack((value, 3. * present.to(value.dtype)), dim=-1)


class MaskedSpatial(OriginalRiskPredictor):
    def __init__(self, variant):
        super().__init__(variant)
        self.ego_projection = nn.Linear(4, self.d_model)
        self.network_config.update(ego_dim=4)

    def forward(self, states, actions, mask):
        self._check_inputs(states, actions, mask)
        fields = action_fields(states, actions, mask)
        # Parent encode_fields scales all action channels by 3; pass physical
        # units for acceleration and 3 * flag so the projected flag is binary.
        tokens = self.encode_fields(states, fields)
        return self.readout(self.encode_temporal(self.encode_spatial(tokens), mask))


class MaskedRWB(AdaptedRWB):
    def __init__(self):
        super().__init__()
        self.input_dim = 100
        self.embedding = nn.Linear(self.input_dim, self.embedding.out_features)
        self.network_config.update(input_dim=self.input_dim)

    def forward(self, states, actions, mask):
        return super().forward(states, action_fields(states, actions, mask), mask)


def predictor(variant):
    if variant not in ('m1', 'a_b', 'b0'):
        raise ValueError(variant)
    model = MaskedRWB() if variant == 'b0' else MaskedSpatial(variant)
    model.network_config.update(action_encoding='explicit-mask-v3')
    # Include the resized projection in the optimizer.
    model.optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-5)
    return model


def shape(raw, prior, gate, settings):
    tau, eta = settings['tau'], settings['eta']
    if not math.isfinite(tau) or tau <= 0 or not 0 <= eta <= 1 or not 0 <= gate <= 1:
        raise ValueError('Invalid risk shaping parameters')
    scores = {}
    sums = dict(raw_score=0., calibrated_probability=0., excess_probability=0.,
                risk_cost_v2_shadow=0., risk_cost_v3_actual=0., active=0)
    for key, score in raw.items():
        probability = prior_probability(score, prior)
        q = max(0., probability - prior) if score > .5 else 0.
        signal = gate * ((1 - eta) * q + eta * q / (q + tau))
        scores[key] = signal
        sums['raw_score'] += score
        sums['calibrated_probability'] += probability
        sums['excess_probability'] += q
        sums['risk_cost_v2_shadow'] += 3 * gate * q
        sums['risk_cost_v3_actual'] += 3 * signal
        sums['active'] += int(signal > 0)
    return scores, sums


class DiagnosticBuffer(JointRiskBuffer):
    """Read labels only after resolution. Statistics never feed the policy."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.resolved_scores = []
        self.costs = []
        self.passive_frames = self.frames = 0

    def _write(self, row, label, reason, end_step):
        super()._write(row, label, reason, end_step)
        if label is None:
            return
        mask = row['valid_mask']
        self.frames += int(mask.sum())
        self.passive_frames += int(((row['action_seq'][:, 0] == -6.) & mask).sum())
        self.resolved_scores.append((row['score'], row['probability_estimate'], label))

    def epoch_summary(self):
        summary = dict(resolved=len(self.resolved_scores), frames=self.frames,
                       passive_frames=self.passive_frames,
                       risk_cost_p50_p90_p99=np.percentile(self.costs, [50, 90, 99]).tolist()
                       if self.costs else None)
        if self.resolved_scores:
            score, probability, y = np.asarray(self.resolved_scores).T
            # Group ties before integrating the stepwise precision-recall curve.
            order = np.argsort(-score)
            ends = np.r_[score[order][1:] != score[order][:-1], True]
            hits = np.cumsum(y[order])[ends]
            precision = hits / (np.flatnonzero(ends) + 1)
            summary['average_precision'] = (float(np.diff(np.r_[0., hits]) @ precision / hits[-1])
                                            if hits[-1] else None)
            summary['brier'] = float(np.mean((probability - y) ** 2))
            bins = np.minimum((score * 10).astype(int), 9)
            summary['score_bins'] = dict(
                count=np.bincount(bins, minlength=10).tolist(),
                positives=np.bincount(bins, weights=y, minlength=10).tolist(),
                predicted=np.bincount(bins, weights=probability, minlength=10).tolist())
        self.resolved_scores.clear()
        self.costs.clear()
        self.frames = self.passive_frames = 0
        return summary
