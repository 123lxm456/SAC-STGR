"""Versioned model selection shared by training and frozen evaluation."""
from algos.experiment_scope import ABLATION_PROFILE
from algos.p5_models import create_p5_predictor
from algos.transformer_risk_model import TransformerRiskPredictor


class AdaptedRWB(TransformerRiskPredictor):
    """SAC-RWB temporal network with M1 physical-action scaling and padding."""

    def __init__(self):
        super().__init__(98, 1, d_model=128, nhead=4, num_layers=2)
        self.network_config = dict(
            p5_variant='b0', architecture='sac-rwb-adapted-v1', input_dim=99,
            d_model=128, nhead=4, temporal_layers=2, spatial_layers=0,
            feedforward_dim=self.transformer.layers[0].linear1.out_features,
            readout='last_step', recency_beta=0.2, use_recency_bias=True,
            action_scale=3.0, valid_mask=True)

    def forward(self, state_seq, action_seq, valid_mask):
        return super().forward(state_seq, action_seq / 3.0, valid_mask)


def worker_predictor(variant, protocol):
    if protocol.get('profile') in (ABLATION_PROFILE, 'stgr-v2') and variant == 'b0':
        return AdaptedRWB()
    return create_p5_predictor(variant, protocol_version=protocol.get('version'))
