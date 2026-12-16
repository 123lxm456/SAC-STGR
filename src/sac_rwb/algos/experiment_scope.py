"""The seven experiments explicitly requested in chapter 3.4."""

VERSION = 'original-v1'
RISK_VARIANTS = ('m1', 'b0', 'a_b')
SAC_VARIANTS = ('m1', 'b0', 'a_b', 's0')
LEARNING_VARIANTS = SAC_VARIANTS + ('ppo', 'mixed')
SYSTEM_VARIANTS = ('ppo', 'fcfs', 'mixed')
ALL_VARIANTS = SAC_VARIANTS + SYSTEM_VARIANTS
ABLATION_PROFILE = 'm1-ablation-200-rwb-v2'
ABLATION_NAMES = {'s0': 'w/o risk predictor', 'b0': 'w/o spatial interaction',
                  'a_b': 'w/o biased attention'}
ABLATIONS = tuple(ABLATION_NAMES)
M1_PROTOCOL_SHA256 = 'f8da8fb57b499e71f8d49bcfe94dd78abbf9826acbf6106650167f7e02c61763'


def ablation_protocol(variant):
    """Vary only the job matrix of the completed joint M1 protocol."""
    import hashlib
    import json
    from pathlib import Path
    if variant not in ABLATIONS:
        raise ValueError('Expected one M1 ablation')
    path = Path(__file__).resolve().parents[3] / 'plan/fresh_experiments.json'
    base = validate_fresh_protocol(json.loads(path.read_text(encoding='utf-8')))
    if hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest() != M1_PROTOCOL_SHA256:
        raise ValueError('Fresh protocol differs from completed M1')
    return dict(base, profile=ABLATION_PROFILE, experiments=[variant], policy_variants=[variant],
                experiment_name=ABLATION_NAMES[variant],
                predictor_architecture={'s0': 'none', 'b0': 'sac-rwb-adapted-v1',
                                        'a_b': 'stgr-beta-zero'}[variant],
                risk_variants=[] if variant == 's0' else [variant], system_references_required=[],
                acceptance='One SAC ablation, 3 paired seeds, 200000 decisions and 1000 test steps per seed')


def validate_fresh_protocol(p):
    expected = dict(version='original-v1', implementation_revision='joint-progress-20261208',
                    metric_schema='reference-cr-v1', reward_version='physical-progress-v4',
                    research_run=True, main_variant='m1', risk_training_mode='balanced-retained-v1',
                    ppo_numerics_version='latent-kl-v4')
    for key, value in expected.items():
        if p.get(key) != value:
            raise ValueError('Fresh protocol mismatch: ' + key)
    for key, value in dict(experiments=['m1', 'fcfs', 'ppo'], risk_variants=['m1'],
                           policy_variants=['m1', 'ppo'], system_references_required=['fcfs', 'ppo'],
                           training_seeds=[11, 23, 37]).items():
        if p.get(key) != value:
            raise ValueError('Fresh experiment matrix mismatch: ' + key)
    hp = p['online']
    if (hp['episodes'], hp['episode_decisions'], hp['decision_steps']) != (200, 1000, 200000):
        raise ValueError('Require exactly 200 x 1000 decision steps')
    if p['evaluation'] != dict(simulation_steps=1000, seeds=[11, 23, 37], densities={'nominal': 1.0}):
        raise ValueError('Require three same-seed 1000-step tests')
    if p.get('label_protocol') != 'p4-h10-v1':
        raise ValueError('Require unchanged physical H10 labels')
    if p.get('storage') != dict(journal_compression='gzip', replay_storage='memmap'):
        raise ValueError('Require compressed journals and disposable disk replay')
    if p.get('ppo') != dict(rollout_decisions=1000, gamma=.99, gae_lambda=.95, clip_ratio=.2,
                           epochs=10, batch_size=256, learning_rate=.0003, target_kl=.01):
        raise ValueError('Keep existing PPO hyperparameters')
    if any(key in p for key in ('offline', 'calibration', 'sensitivity', 'extra_ablations')):
        raise ValueError('Extra experiments outside scope')
    return p


def validate_protocol(protocol):
    if protocol.get('profile') == ABLATION_PROFILE:
        variants = protocol.get('experiments', [])
        if len(variants) != 1 or protocol != ablation_protocol(variants[0]):
            raise ValueError('Ablation differs from frozen M1 controls')
        return protocol
    if protocol.get('profile') == 'm1-fcfs-ppo-200-v1':
        return validate_fresh_protocol(protocol)
    if protocol.get('version') != VERSION:
        raise ValueError('The current entry requires original-v1')
    ppo_paired = protocol.get('profile') == 'ppo-paired-v1'
    if protocol.get('main_variant') != ('ppo' if ppo_paired else 'm1'):
        raise ValueError('The main variant must be ' + ('ppo' if ppo_paired else 'm1'))
    if (protocol.get('implementation_revision') == 'risk-balanced-20261203' and
            protocol.get('metric_schema') != 'reference-cr-v1'):
        raise ValueError('Optimized runs require the unchanged reference-cr-v1 metric schema')
    single = protocol.get('profile') == 'm1-s0-single-v1'
    paired = protocol.get('profile') in ('m1-s0-paired-v1', 'ppo-paired-v1')
    limited = single or paired
    if protocol.get('profile') not in (None, 'm1-s0-single-v1', 'm1-s0-paired-v1', 'ppo-paired-v1'):
        raise ValueError('Unknown execution profile')
    if single and protocol.get('research_run') is not False:
        raise ValueError('A single seed is a descriptive run, not multi-seed research acceptance')
    if paired and protocol.get('research_run') is not True:
        raise ValueError('The paired profile requires three-seed research_run=True')
    for key, expected in (('risk_variants', ('m1',) if limited else RISK_VARIANTS),
                          ('policy_variants', ('m1', 's0') if limited else LEARNING_VARIANTS),
                          ('system_references_required', () if limited else SYSTEM_VARIANTS),
                          ('experiments', ('m1', 's0') if limited else ALL_VARIANTS)):
        if ppo_paired:
            expected = () if key == 'risk_variants' else ('ppo',)
        values = protocol.get(key, [])
        if len(values) != len(expected) or set(values) != set(expected):
            raise ValueError('Unexpected or missing experiments in ' + key)
    budget = 300000 if paired else 100000
    if protocol.get('online', {}).get('decision_steps') != budget:
        raise ValueError('Exactly {:,} decision steps are required'.format(budget))
    evaluation = protocol.get('evaluation', {})
    if evaluation.get('densities') != {'nominal': 1.0}:
        raise ValueError('Only the common nominal test flow is in scope')
    seeds, test = protocol.get('training_seeds', []), evaluation.get('seeds', [])
    if single:
        if (len(seeds) != 1 or test != seeds
                or type(seeds[0]) is not int or seeds[0] < 0):
            raise ValueError('M1/w/o risk predictor single profile requires one common training/test RNG seed')
        if (protocol['online'].get('episode_decisions') != 1000
                or protocol['online'].get('episodes') != 100):
            raise ValueError('The single profile requires exactly 100 episodes of 1,000 decisions')
    elif paired:
        if ppo_paired and seeds != [11, 23, 37]:
            raise ValueError('PPO must retain the historical M1/w/o risk predictor seeds 11, 23, 37')
        if (len(seeds) != 3 or len(set(seeds)) != 3 or test != seeds
                or any(type(s) is not int or s < 0 for s in seeds)):
            raise ValueError('Three unique common training/test seeds in matching order are required')
        if (protocol['online'].get('episode_decisions') != 1000
                or protocol['online'].get('episodes') != 300):
            raise ValueError('The paired profile requires 300 episodes of 1,000 decisions')
    elif (len(seeds) < 3 or len(set(seeds)) != len(seeds)
            or len(test) < 3 or len(set(test)) != len(test)
            or any(type(s) is not int or s < 0 for s in seeds + test)
            or set(seeds) & set(test)):
        raise ValueError('Three distinct paired training/test seeds, disjoint across splits, are required')
    horizon = 1500 if paired else 1000 if single else 3600
    if evaluation.get('simulation_steps') != horizon:
        raise ValueError('The common evaluation horizon must be {} simulation steps'.format(
            format(horizon, ',')))
    if protocol.get('label_protocol') != 'p4-h10-v1':
        raise ValueError('All risk groups must use the same H=10 label protocol')
    if protocol.get('reward_version') not in ('physical-progress-v3', 'source-reward-v1'):
        raise ValueError('A versioned common reward is required')
    if protocol.get('metric_schema') is not None:
        if protocol['metric_schema'] != 'reference-cr-v1':
            raise ValueError('Unknown metric schema')
        if protocol.get('reward_version') != 'source-reward-v1':
            raise ValueError('The source-aligned revision requires the common source reward')
        revision = protocol.get('implementation_revision')
        if revision not in ('source-aligned-20261202', 'risk-balanced-20261203'):
            raise ValueError('Missing source-aligned implementation revision')
        if revision == 'risk-balanced-20261203':
            if protocol.get('risk_training_mode') != 'balanced-retained-v1':
                raise ValueError('Optimized revision requires balanced-retained-v1')
            if 'risk_positive_prior_floor' in protocol.get('online', {}):
                raise ValueError('Balanced scores must not use a natural-prior loss floor')
        elif protocol.get('risk_training_mode') is not None:
            raise ValueError('A new risk training objective requires a new implementation revision')
    floor = protocol.get('online', {}).get('risk_positive_prior_floor', 0.0)
    if not isinstance(floor, (int, float)) or isinstance(floor, bool) or not 0 <= floor < 0.5:
        raise ValueError('risk_positive_prior_floor must lie in [0, 0.5)')
    if any(key in protocol for key in ('offline', 'calibration', 'sensitivity', 'extra_ablations')):
        raise ValueError('Additional experiments are outside the requested scope')
    if ppo_paired:
        if protocol.get('ppo_numerics_version') != 'latent-kl-v4':
            raise ValueError('PPO revision changed; use a fresh latent-kl-v4 paired run')
        expected_ppo = dict(rollout_decisions=1000, gamma=0.99, gae_lambda=0.95,
                            clip_ratio=0.2, epochs=10, batch_size=256, learning_rate=0.0003, target_kl=0.01)
        if protocol.get('ppo') != expected_ppo:
            raise ValueError('PPO paired profile requires the existing baseline hyperparameters')
        if protocol.get('metric_schema') != 'reference-cr-v1' or protocol.get('reward_version') != 'source-reward-v1':
            raise ValueError('PPO must retain the historical metric and common reward definitions')
        if protocol.get('storage', {}).get('journal_compression') != 'gzip':
            raise ValueError('PPO paired physical journals must use gzip')
    return protocol
