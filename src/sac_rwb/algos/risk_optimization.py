"""Versioned risk training repair; does not alter traffic evaluation or SAC.

Balanced scores are discriminative scores under a 50:50 sampling distribution,
not calibrated natural collision probabilities. Historical real labels remain
eligible after leaving the recent natural-prevalence window.
"""
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from algos.main_risk import NaturalWindowBuffer

REVISION = 'risk-balanced-20261203'
MODE = 'balanced-retained-v1'


class RetainedRiskBuffer(NaturalWindowBuffer):
    def __init__(self, *args, sampling_seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.sampling_rng = random.Random(sampling_seed)

    def sampling_status(self, batch_size=128):
        negative, positive = len(self.active_buffer), len(self.risk_active_buffer)
        reason = ('insufficient_negatives' if negative < batch_size // 2 else
                  'insufficient_positives' if positive < min(8, batch_size // 2) else 'ready')
        return dict(negative_pool=negative, positive_pool=positive,
                    natural_window_size=len(self.natural_window), natural_prevalence=self.prevalence,
                    status=reason)

    def sample(self, batch_size):
        if batch_size < 2 or batch_size % 2:
            raise ValueError('An even batch size >= 2 is required')
        if self.sampling_status(batch_size)['status'] != 'ready':
            return None, None, None, None
        half = batch_size // 2
        positives = (self.sampling_rng.sample(list(self.risk_active_buffer), half)
                     if len(self.risk_active_buffer) >= half else
                     self.sampling_rng.choices(list(self.risk_active_buffer), k=half))
        rows = self.sampling_rng.sample(list(self.active_buffer), half) + positives
        self.sampling_rng.shuffle(rows)
        return tuple(np.asarray([row[key] for row in rows], dtype=dtype)
                     for key, dtype in (('state_seq', np.float32), ('action_seq', np.float32),
                                        ('valid_mask', np.bool_), ('label', np.float32)))


def centered_risk_signal(score):
    """Zero cost for a neutral balanced classifier; bounded excess-risk cost."""
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Risk score must be finite in [0,1]')
    return max(0.0, 2.0 * score - 1.0)


def corrected_probability(score, prior):
    if not 0 < prior < 1:
        raise ValueError('Calibration needs a smoothed prior')
    return score * prior / (score * prior + (1 - score) * (1 - prior))


def isolated_balanced_update(model, batch, device, seed, natural=None, prior=None, calibration_weight=0.):
    """Restore all policy/environment torch RNG streams after risk dropout.

    A per-update seed makes the risk stream reproducible without consuming
    policy action/replay randomness. All CUDA generators are saved because
    torch.manual_seed seeds all devices, even when the model runs on CPU.
    """
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        tensors = [torch.as_tensor(value, device=device) for value in batch]
        labels = tensors[3]
        if (not bool(((labels == 0) | (labels == 1)).all()) or
                float(labels.mean()) != 0.5):
            raise ValueError('Balanced BCE requires exactly 50:50 real labels')
        model.train()
        predictions = model(*tensors[:3])
        losses = F.binary_cross_entropy(predictions, labels, reduction='none')
        loss = losses.mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite risk loss')
        diagnostics = dict(loss=float(loss.detach().cpu()),
            positive_loss=float(losses[labels == 1].mean().detach().cpu()),
            negative_loss=float(losses[labels == 0].mean().detach().cpu()),
            positive_score_mean=float(predictions[labels == 1].mean().detach().cpu()),
            negative_score_mean=float(predictions[labels == 0].mean().detach().cpu()),
            positive_recall_at_half=float((predictions[labels == 1] >= .5).float().mean().cpu()),
            negative_false_alarm_at_half=float((predictions[labels == 0] >= .5).float().mean().cpu()))
        if natural is not None and calibration_weight:
            if not 0 < prior < 1 or calibration_weight < 0:
                raise ValueError('Invalid calibration settings')
            ns, na, mask, targets = [torch.as_tensor(v, device=device) for v in natural]
            score = model(ns, na, mask)
            probability = corrected_probability(score, prior)
            calibration = F.binary_cross_entropy(probability, targets)
            loss = loss + calibration_weight * calibration
            if not bool(torch.isfinite(loss)):
                raise ValueError('Nonfinite joint risk loss')
            diagnostics.update(natural_bce=calibration.detach().item(),
                               natural_brier=(probability - targets).square().mean().detach().item(),
                               objective=loss.detach().item())
        model.optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(norm)):
            raise ValueError('Nonfinite risk gradients')
        model.optimizer.step()
        diagnostics['gradient_norm_before_clip'] = float(norm.detach().cpu())
        return diagnostics
