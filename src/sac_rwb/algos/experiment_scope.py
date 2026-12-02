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
    single = protocol.get('profile') == 'm1-s0-single-v1'
    if protocol.get('profile') not in (None, 'm1-s0-single-v1'):
        raise ValueError('Unknown execution profile')
    if single and protocol.get('research_run') is not False:
        raise ValueError('A single seed is a descriptive run, not multi-seed research acceptance')
    for key, expected in (('risk_variants', ('m1',) if single else RISK_VARIANTS),
                          ('policy_variants', ('m1', 's0') if single else LEARNING_VARIANTS),
                          ('system_references_required', () if single else SYSTEM_VARIANTS),
                          ('experiments', ('m1', 's0') if single else ALL_VARIANTS)):
        values = protocol.get(key, [])
        if len(values) != len(expected) or set(values) != set(expected):
            raise ValueError('Unexpected or missing experiments in ' + key)
    if protocol.get('online', {}).get('decision_steps') != 100000:
        raise ValueError('Exactly 100,000 decision steps are required')
    evaluation = protocol.get('evaluation', {})
    if evaluation.get('densities') != {'nominal': 1.0}:
        raise ValueError('Only the common nominal test flow is in scope')
    seeds, test = protocol.get('training_seeds', []), evaluation.get('seeds', [])
    if single:
        if (len(seeds) != 1 or test != seeds
                or type(seeds[0]) is not int or seeds[0] < 0):
            raise ValueError('M1/S0 single profile requires one common training/test RNG seed')
        if (protocol['online'].get('episode_decisions') != 1000
                or protocol['online'].get('episodes') != 100):
            raise ValueError('The single profile requires exactly 100 episodes of 1,000 decisions')
    elif (len(seeds) < 3 or len(set(seeds)) != len(seeds)
            or len(test) < 3 or len(set(test)) != len(test)
            or any(type(s) is not int or s < 0 for s in seeds + test)
            or set(seeds) & set(test)):
        raise ValueError('Three distinct paired training/test seeds, disjoint across splits, are required')
    if evaluation.get('simulation_steps') != (1000 if single else 3600):
        raise ValueError('The common evaluation horizon must be {} simulation steps'.format(
            '1,000' if single else '3,600'))
    if protocol.get('label_protocol') != 'p4-h10-v1':
        raise ValueError('All risk groups must use the same H=10 label protocol')
    if protocol.get('reward_version') not in ('physical-progress-v3', 'source-reward-v1'):
        raise ValueError('A versioned common reward is required')
    if protocol.get('metric_schema') is not None:
        if protocol['metric_schema'] != 'reference-cr-v1':
            raise ValueError('Unknown metric schema')
        if protocol.get('reward_version') != 'source-reward-v1':
            raise ValueError('The source-aligned revision requires the common source reward')
        if protocol.get('implementation_revision') != 'source-aligned-20261202':
            raise ValueError('Missing source-aligned implementation revision')
    floor = protocol.get('online', {}).get('risk_positive_prior_floor', 0.0)
    if not isinstance(floor, (int, float)) or isinstance(floor, bool) or not 0 <= floor < 0.5:
        raise ValueError('risk_positive_prior_floor must lie in [0, 0.5)')
    if any(key in protocol for key in ('offline', 'calibration', 'sensitivity', 'extra_ablations')):
        raise ValueError('Additional experiments are outside the requested scope')
    return protocol
