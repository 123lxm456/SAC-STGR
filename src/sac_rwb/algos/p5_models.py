"""Versioned risk factory. original-v1 selects only the four original SAC groups.

The default and explicit older versions serve historical checkpoint readers.
"""

import torch
from torch import nn
from algos.online_risk import create_risk_predictor, OnlineSpatioTemporalRiskPredictor
from algos.transformer_risk_model import RiskExperienceBuffer

RISK_VARIANTS = ('b0', 'm1', 'a_b')
VARIANTS = RISK_VARIANTS + ('s0',)


class AblationPredictor(OnlineSpatioTemporalRiskPredictor):
    def __init__(self, variant):
        if variant != 'a_b':
            raise ValueError('Unknown ablation: ' + variant)
        super().__init__(use_recency_bias=False)
        self.variant = variant
        # Preserve the existing w/o biased attention optimizer and checkpoint layout.
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-5, weight_decay=1e-5)


class NoRiskPredictor(nn.Module):
    """w/o risk predictor preserves physical action/history collection, with exactly zero risk."""
    def __init__(self):
        super().__init__()
        self.buffer = RiskExperienceBuffer()

    def forward(self, states, actions, mask):
        return states.new_zeros(states.shape[0])


def create_p5_predictor(variant, protocol_version=None):
    if protocol_version == 'original-v1':
        from algos.original_models import OriginalRiskPredictor
        if variant in ('m1', 'b0', 'a_b'):
            model = OriginalRiskPredictor(variant)
        elif variant == 's0':
            model = NoRiskPredictor()
        else:
            raise ValueError('Not an original SAC experiment: ' + variant)
    elif variant == 'm1' and protocol_version == 'main-v3':
        from algos.main_risk import MainRiskPredictor
        model = MainRiskPredictor()
    elif variant == 'a_fixed_bias' and protocol_version == 'main-v3':
        model = create_risk_predictor('m1')
    elif variant in ('b0', 'm1'):
        model = create_risk_predictor(variant)
    elif variant == 's0':
        model = NoRiskPredictor()
    else:
        model = AblationPredictor(variant)
    model.network_config = dict(getattr(model, 'network_config', {}), p5_variant=variant)
    return model
