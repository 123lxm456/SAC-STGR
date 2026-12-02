"""Historical main-v3 model, plus common risk-buffer/loss training utilities.

The current original-v1 model is defined in original_models.py.
"""

import torch
from torch import nn
import numpy as np
from collections import deque
import random
from algos.online_risk import OnlineSpatioTemporalRiskPredictor
from algos.horizon_risk import HorizonRiskBuffer


class NaturalWindowBuffer(HorizonRiskBuffer):
    """Use one chronological label window for both the prior and class pools."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.natural_window = deque(maxlen=kwargs.get('max_size', 10000))

    def _write(self, row, label, reason, end_step):
        super()._write(row, label, reason, end_step)
        if label is not None and self.metadata['split'] == 'train':
            pool = self.risk_active_buffer if label else self.active_buffer
            self.natural_window.append(pool[-1])

    @property
    def prevalence(self):
        return sum(r['label'] for r in self.natural_window) / max(1, len(self.natural_window))

    def sample(self, batch_size):
        if batch_size < 2 or batch_size % 2:
            raise ValueError('An even batch size >= 2 is required')
        pools = [[row for row in self.natural_window if row['label'] == label]
                 for label in (0, 1)]
        half = batch_size // 2
        if len(pools[0]) < half or len(pools[1]) < min(8, half):
            return None, None, None, None
        positives = (random.sample(pools[1], half) if len(pools[1]) >= half
                     else random.choices(pools[1], k=half))
        rows = random.sample(pools[0], half) + positives
        return tuple(np.asarray([row[key] for row in rows], dtype=dtype)
                     for key, dtype in (('state_seq', np.float32), ('action_seq', np.float32),
                                        ('valid_mask', np.bool_), ('label', np.float32)))


class MainRiskPredictor(OnlineSpatioTemporalRiskPredictor):
    """Historical main-v3 M1; never selected for an original-v1 run."""
    def __init__(self):
        super().__init__(use_recency_bias=False)
        self.ego_norm = nn.LayerNorm(self.d_model)
        self.flow_norm = nn.LayerNorm(self.d_model)
        # TransformerEncoder clones layers with identical initial weights.
        # Initialize each layer independently without changing historical M1.
        for layer in self.temporal_encoder.layers:
            nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
            for module in layer.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=3e-5, weight_decay=1e-5)
        self.network_config = dict(d_model=64, nhead=4, spatial_layers=1,
                                   temporal_layers=2, feedforward_dim=128,
                                   use_recency_bias=False, action_scale=3.0,
                                   field_projection_layernorm=True,
                                   independent_temporal_initialization=True)

    def encode_fields(self, state_seq, action_seq):
        # State fields already use Env's distance/speed/wait/queue scales.
        # Preserve their meaning; only physical acceleration needs rescaling.
        ego, flows = self.split_fields(state_seq, action_seq / 3.0)
        tokens = torch.cat((self.ego_norm(self.ego_projection(ego)).unsqueeze(2),
                            self.flow_norm(self.flow_projection(flows))), dim=2)
        ids = torch.arange(self.TOKEN_COUNT, device=tokens.device)
        return tokens + self.token_embedding(ids)[None, None]


def risk_weight(updates, minimum_updates=100, ramp_updates=200):
    """Do not reward an untrained classifier; smoothly introduce its output."""
    return min(1.0, max(0.0, (updates - minimum_updates) / ramp_updates))


def risk_reward_signal(score, effective_prior):
    """Convert a cost-sensitive classifier score into excess-risk reward input.

    Balanced sampling plus prior weights makes ``effective_prior`` the optimum
    output of an uninformative classifier.  Penalizing the raw score therefore
    charges every ordinary transition a background risk cost.  Subtract that
    neutral point and rescale the remaining interval, preserving [0, 1].
    """
    if not 0 <= score <= 1 or not 0 <= effective_prior < 1:
        raise ValueError('Risk score/prior must lie in [0,1]')
    return min(1.0, max(0.0, (score - effective_prior) / (1.0 - effective_prior)))


def prior_weighted_update(model, batch, prevalence, device, positive_prior_floor=0.0):
    """Prior-weighted BCE from a 50:50 stratified batch; cost-sensitive with a floor.

    Separate capped class pools cannot estimate prevalence. The caller supplies
    the rate from a single chronological window of resolved, uncensored labels.
    Scores remain estimates under policy shift, not calibrated probabilities.
    """
    if not 0 < prevalence < 1:
        raise ValueError('Both natural classes are required')
    if not 0 <= positive_prior_floor < 0.5:
        raise ValueError('positive_prior_floor must lie in [0, 0.5)')
    tensors = [torch.as_tensor(x, device=device) for x in batch]
    labels = tensors[3]
    if not bool(((labels == 0) | (labels == 1)).all()) or float(labels.mean()) != 0.5:
        raise ValueError('Expected an exactly balanced binary batch')
    model.train()
    predictions = model(*tensors[:3])
    # A rare-event prior can almost erase the positive gradient. The floor is
    # an explicit cost-sensitive objective, not a probability calibration.
    effective_prior = max(prevalence, positive_prior_floor)
    weights = torch.where(labels == 1, 2 * effective_prior, 2 * (1 - effective_prior))
    loss = (weights * torch.nn.functional.binary_cross_entropy(
        predictions, labels, reduction='none')).mean()
    if not bool(torch.isfinite(loss)):
        raise ValueError('Nonfinite risk loss')
    model.optimizer.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not bool(torch.isfinite(norm)):
        raise ValueError('Nonfinite risk gradients')
    model.optimizer.step()
    return float(loss.detach().cpu())
