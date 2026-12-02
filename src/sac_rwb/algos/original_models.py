"""New spatiotemporal model and source-aligned paper ablations."""

import torch
from torch import nn
from algos.online_risk import OnlineSpatioTemporalRiskPredictor


class OriginalRiskPredictor(OnlineSpatioTemporalRiskPredictor):
    def __init__(self, variant):
        if variant not in ('m1', 'b0', 'a_b'):
            raise ValueError('Unknown original risk experiment: ' + variant)
        super().__init__(use_recency_bias=variant != 'a_b')
        self.variant = variant
        # The state fields are already normalized, while the commanded action
        # is physical acceleration in [-3, 3] m/s^2.  Normalize only that field
        # and stabilize the heterogeneous ego/flow projections.
        self.ego_norm = nn.LayerNorm(self.d_model)
        self.flow_norm = nn.LayerNorm(self.d_model)
        for layer in self.temporal_encoder.layers:
            nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
            for module in layer.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
        if variant == 'b0':
            # Remove all attention between spatial tokens. Temporal attention
            # still processes the history of each fixed token independently.
            del self.spatial_encoder
            del self.readout_attention
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-5, weight_decay=1e-5)
        self.network_config = dict(
            d_model=64, nhead=4, spatial_layers=0 if variant == 'b0' else 1,
            temporal_layers=2, feedforward_dim=128,
            use_recency_bias=variant != 'a_b', recency_beta=0.0 if variant == 'a_b' else 0.2,
            spatial_readout='mean' if variant == 'b0' else 'ego_query_attention',
            field_projection_layernorm=True, action_scale=3.0,
            independent_temporal_initialization=True, p5_variant=variant)

    def encode_fields(self, state_seq, action_seq):
        ego, flows = self.split_fields(state_seq, action_seq / 3.0)
        tokens = torch.cat((
            self.ego_norm(self.ego_projection(ego)).unsqueeze(2),
            self.flow_norm(self.flow_projection(flows)),
        ), dim=2)
        token_ids = torch.arange(self.TOKEN_COUNT, device=tokens.device)
        return tokens + self.token_embedding(token_ids)[None, None, :, :]

    def encode_spatial(self, tokens):
        if self.variant == 'b0':
            return tokens
        return super().encode_spatial(tokens)

    def readout(self, temporal):
        if self.variant == 'b0':
            last = temporal[:, -1]
            return self.classifier(torch.cat((last[:, 0], last[:, 1:].mean(dim=1)), dim=-1)).squeeze(-1)
        return super().readout(temporal)
