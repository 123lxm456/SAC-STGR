"""Complete model and ablations from the original experimental design."""

import torch
from algos.online_risk import OnlineSpatioTemporalRiskPredictor


class OriginalRiskPredictor(OnlineSpatioTemporalRiskPredictor):
    def __init__(self, variant):
        if variant not in ('m1', 'b0', 'a_b'):
            raise ValueError('Unknown original risk experiment: ' + variant)
        super().__init__(use_recency_bias=variant != 'a_b')
        self.variant = variant
        if variant == 'b0':
            # Remove all attention between spatial tokens. Temporal attention
            # still processes the history of each fixed token independently.
            del self.spatial_encoder
            del self.readout_attention
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=3e-5, weight_decay=1e-5)
        self.network_config = dict(
            d_model=64, nhead=4, spatial_layers=0 if variant == 'b0' else 1,
            temporal_layers=2, feedforward_dim=128,
            use_recency_bias=variant != 'a_b', recency_beta=0.0 if variant == 'a_b' else 0.2,
            spatial_readout='mean' if variant == 'b0' else 'ego_query_attention',
            field_projection_layernorm=False, action_scale=1.0,
            independent_temporal_initialization=False, p5_variant=variant)

    def encode_spatial(self, tokens):
        if self.variant == 'b0':
            return tokens
        return super().encode_spatial(tokens)

    def readout(self, temporal):
        if self.variant == 'b0':
            last = temporal[:, -1]
            return self.classifier(torch.cat((last[:, 0], last[:, 1:].mean(dim=1)), dim=-1)).squeeze(-1)
        return super().readout(temporal)
