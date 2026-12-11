"""Portable, append-only comparison plans. No heavy imports or simulator startup."""
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[4]
BASELINE = 'joint-20261208T141950408833973'
PROFILE = 'mixed-author-200-v1'
SEEDS = (11, 23, 37)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sources():
    return {p.relative_to(ROOT).as_posix(): sha(p)
            for folder in ('src/sac_rwb', 'scripts') for p in sorted((ROOT / folder).rglob('*.py'))}


def protected_output(output, baseline):
    output, baseline = Path(output).resolve(), Path(baseline).resolve()
    if output == baseline or baseline in output.parents or output in baseline.parents:
        raise ValueError('Output must be disjoint from existing baseline data')
    return output


def baseline_inventory(baseline):
    baseline = Path(baseline)
    plan = read(baseline / 'plan.json')
    p = plan['protocol']
    if (p.get('profile') != 'm1-fcfs-ppo-200-v1' or p['training_seeds'] != list(SEEDS)
            or p['online']['decision_steps'] != 200000
            or p['evaluation'] != dict(simulation_steps=1000, seeds=list(SEEDS), densities={'nominal': 1.0})):
        raise ValueError('Not the reviewed completed baseline protocol')
    # Changes to orchestration are allowed in this new plan; physical semantics are not.
    for name in ('src/sac_rwb/Env.py', 'src/sac_rwb/core/sumo_interface.py',
                 'src/sac_rwb/core/physical_reward.py', 'src/sac_rwb/algos/p5_metrics.py',
                 'src/sac_rwb/core/NetMap.py'):
        if sha(ROOT / name) != plan['source_sha256'][name]:
            raise ValueError('Shared physical implementation differs from baseline: ' + name)
    inventory = {'plan.json': sha(baseline / 'plan.json')}
    for variant in ('m1', 'ppo', 'fcfs'):
        for seed in SEEDS:
            paths = ['closed-loop/{}/{}/nominal/{}/result.json'.format(variant, seed, seed)]
            if variant != 'fcfs':
                paths.append('online/{}/{}/result.json'.format(variant, seed))
            for name in paths:
                result = read(baseline / name)
                if not result.get('completed') or result['protocol_sha256'] != plan['protocol_sha256']:
                    raise ValueError('Missing completed baseline: ' + name)
                if name.startswith('online') and result['decision_steps'] != 200000:
                    raise ValueError('Incomplete baseline training')
                if name.startswith('closed-loop'):
                    if result['metrics']['simulation_steps'] != 1000 or result['evaluation_seed'] != seed:
                        raise ValueError('Baseline test horizon/seed mismatch')
                inventory[name] = sha(baseline / name)
    for split in ('train', 'test-nominal'):
        for path in sorted((baseline / 'scenarios' / split).rglob('*')):
            if path.is_file():
                inventory[path.relative_to(baseline).as_posix()] = sha(path)
    return inventory


def prepare(output, baseline=None, execution='common'):
    baseline = Path(baseline or ROOT / 'experiments' / BASELINE).resolve()
    output = protected_output(output, baseline)
    if execution not in ('common', 'author'):
        raise ValueError('Execution must be common or author')
    inventory = baseline_inventory(baseline)
    reference = read(baseline / 'plan.json')
    source_manifest = read(Path(__file__).with_name('source_manifest.json'))
    output.mkdir(parents=True, exist_ok=False)
    scenes = {}
    for split in ('train', 'test-nominal'):
        destination = output / 'scenarios' / split
        shutil.copytree(str(baseline / 'scenarios' / split), str(destination))
        config = destination / 'osm.sumocfg'
        tree = ET.parse(str(config))
        tree.find('./input/net-file').set('value', str(ROOT / 'src/sac_rwb/real_data/CSeditClean_1.net_threelegs.xml'))
        route_node = tree.find('./input/route-files')
        route_files = [destination / Path(name).name for name in route_node.get('value').split(',')]
        if not all(p.is_file() for p in route_files):
            raise ValueError('Frozen route references cannot be relocated')
        route_node.set('value', ','.join(str(p) for p in route_files))
        # SUMO outputs must never point into the historical run.
        if tree.find('./output') is not None:
            raise ValueError('Unexpected scenario output directives; review before use')
        tree.write(str(config), encoding='utf-8', xml_declaration=True)
        old = reference['scenarios']['train' if split == 'train' else 'test-nominal']
        scenes[split] = dict(config=str(config), network=str(ROOT / 'src/sac_rwb/real_data/CSeditClean_1.net_threelegs.xml'),
                             scenario_id=old['scenario_id'], density=old.get('density', 'nominal'),
                             demand_elements=old['demand_elements'])
    protocol = dict(version='original-v1', profile=PROFILE, implementation_revision='wang-author-code-v1',
                    metric_schema='reference-cr-v1', reward_version='physical-progress-v4',
                    training_seeds=list(SEEDS),
                    online=dict(episodes=200, episode_decisions=1000, decision_steps=200000),
                    evaluation=dict(simulation_steps=1000, seeds=list(SEEDS), densities={'nominal': 1.0}),
                    checkpoint_selection='fixed final budget; no test selection',
                    mixed=dict(status='configured', implementation='wang-author-code-v1',
                               doi=source_manifest['doi'], algorithm='Rainbow DQN', observation_dim=96,
                               action_space='Stop/Go', reward='author conflict-aware reward',
                               conflict_resolution='author-code flexible occupancy/wait mechanism',
                               source_revision=source_manifest['source_revision'],
                               source_manifest_sha256=sha(Path(__file__).with_name('source_manifest.json')),
                               adapter_path=str(Path(__file__).with_name('adapter.py')),
                               adapter_sha256=sha(Path(__file__).with_name('adapter.py')),
                               execution=execution, mechanism='flexible',
                               sampling='one nonempty vehicle batch per decision; one replay update per decision after 1000',
                               tensorboard_root=str(output / 'tensorboard')))
    files = {p.relative_to(output).as_posix(): sha(p) for p in (output / 'scenarios').rglob('*') if p.is_file()}
    plan = dict(protocol=protocol, protocol_sha256=canonical_hash(protocol), scenarios=scenes,
                baseline=str(baseline), baseline_files=inventory,
                baseline_protocol_sha256=reference['protocol_sha256'], source_sha256=sources(),
                source_manifest_sha256=sha(Path(__file__).with_name('source_manifest.json')),
                network_sha256=sha(scenes['train']['network']), scenario_files=files)
    atomic_json(output / 'plan.json', plan)
    return plan


def verify(output):
    output = Path(output).resolve()
    plan = read(output / 'plan.json')
    protected_output(output, plan['baseline'])
    p = plan['protocol']
    if (p['profile'] != PROFILE or p['training_seeds'] != list(SEEDS)
            or p['online'] != dict(episodes=200, episode_decisions=1000, decision_steps=200000)
            or p['evaluation'] != dict(simulation_steps=1000, seeds=list(SEEDS), densities={'nominal': 1.0})
            or p['mixed']['mechanism'] != 'flexible'
            or p['mixed']['execution'] not in ('common', 'author')):
        raise ValueError('Reviewed mixed budget or control protocol changed')
    if canonical_hash(p) != plan['protocol_sha256'] or sources() != plan['source_sha256']:
        raise ValueError('Frozen mixed protocol/source changed; prepare a new run')
    if sha(Path(__file__).with_name('source_manifest.json')) != plan['source_manifest_sha256']:
        raise ValueError('Author source provenance changed')
    for root, entries in ((Path(plan['baseline']), plan['baseline_files']), (output, plan['scenario_files'])):
        for name, expected in entries.items():
            if sha(root / name) != expected:
                raise ValueError('Frozen comparison evidence changed: ' + str(root / name))
    if sha(plan['scenarios']['train']['network']) != plan['network_sha256']:
        raise ValueError('Shared network changed')
    return plan
