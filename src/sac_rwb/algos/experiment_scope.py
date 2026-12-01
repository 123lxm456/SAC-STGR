"""The seven experiments explicitly requested in chapter 3.4."""

VERSION = 'original-v1'
RISK_VARIANTS = ('m1', 'b0', 'a_b')
SAC_VARIANTS = ('m1', 'b0', 'a_b', 's0')
LEARNING_VARIANTS = SAC_VARIANTS + ('ppo', 'mixed')
SYSTEM_VARIANTS = ('ppo', 'fcfs', 'mixed')
ALL_VARIANTS = SAC_VARIANTS + SYSTEM_VARIANTS


def validate_protocol(protocol):
    if protocol.get('version') != VERSION:
        raise ValueError('The current entry requires original-v1')
    if protocol.get('main_variant') != 'm1':
        raise ValueError('The complete model must be m1')
    for key, expected in (('risk_variants', RISK_VARIANTS),
                          ('policy_variants', LEARNING_VARIANTS),
                          ('system_references_required', SYSTEM_VARIANTS),
                          ('experiments', ALL_VARIANTS)):
        values = protocol.get(key, [])
        if len(values) != len(expected) or set(values) != set(expected):
            raise ValueError('Unexpected or missing experiments in ' + key)
    if protocol.get('online', {}).get('decision_steps') != 100000:
        raise ValueError('Exactly 100,000 decision steps are required')
    evaluation = protocol.get('evaluation', {})
    if evaluation.get('densities') != {'nominal': 1.0}:
        raise ValueError('Only the common nominal test flow is in scope')
    seeds, test = protocol.get('training_seeds', []), evaluation.get('seeds', [])
    if (len(seeds) < 3 or len(set(seeds)) != len(seeds)
            or len(test) < 3 or len(set(test)) != len(test)
            or any(type(s) is not int or s < 0 for s in seeds + test)
            or set(seeds) & set(test)):
        raise ValueError('Three distinct paired training/test seeds, disjoint across splits, are required')
    if evaluation.get('simulation_steps') != 3600:
        raise ValueError('The common evaluation horizon must be 3,600 simulation steps')
    if protocol.get('label_protocol') != 'p4-h10-v1':
        raise ValueError('All risk groups must use the same H=10 label protocol')
    if protocol.get('reward_version') != 'physical-progress-v3':
        raise ValueError('The common physical reward is required')
    floor = protocol.get('online', {}).get('risk_positive_prior_floor', 0.0)
    if not isinstance(floor, (int, float)) or isinstance(floor, bool) or not 0 <= floor < 0.5:
        raise ValueError('risk_positive_prior_floor must lie in [0, 0.5)')
    if any(key in protocol for key in ('offline', 'calibration', 'sensitivity', 'extra_ablations')):
        raise ValueError('Additional experiments are outside the requested scope')
    return protocol
