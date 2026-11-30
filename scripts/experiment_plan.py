"""Freeze the current protocol, source and shared scenarios for seven experiments."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def protocol_hash(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def build_plan(run, protocol):
    from accept_p5 import scenarios_at
    from algos.p4_data import sha_file
    from algos.experiment_scope import validate_protocol
    validate_protocol(protocol)
    scenarios = scenarios_at(run, protocol)
    scene_files = {str(p.resolve()): sha_file(p) for p in (run / 'scenarios').rglob('*') if p.is_file()}
    return dict(protocol=protocol, protocol_sha256=protocol_hash(protocol), scenarios=scenarios,
                scenario_sha256=scene_files,
                input_sha256={name: sha_file(ROOT / 'src/sac_rwb/real_data' / name) for name in
                              ('newroute1220_start0.xml', 'CSeditClean_1.net_threelegs.xml', 'osm.sumocfg')},
                source_sha256={p.relative_to(ROOT).as_posix(): sha_file(p)
                               for folder in ('src/sac_rwb', 'scripts')
                               for p in (ROOT / folder).rglob('*.py')})


def verify_plan(plan):
    from algos.p4_data import sha_file
    from algos.experiment_scope import validate_protocol
    validate_protocol(plan['protocol'])
    if protocol_hash(plan['protocol']) != plan.get('protocol_sha256'):
        raise ValueError('Frozen experiment protocol changed')
    for key, root in (('source_sha256', ROOT), ('input_sha256', ROOT / 'src/sac_rwb/real_data'),
                      ('scenario_sha256', None)):
        entries = plan.get(key)
        if not entries:
            raise ValueError('Missing frozen evidence inventory: ' + key)
        for name, expected in entries.items():
            path = root / name if root is not None else Path(name)
            if sha_file(path) != expected:
                raise ValueError('Frozen experiment input changed: ' + name)


def mixed_readiness(protocol, device='cpu'):
    from algos.system_baselines import require_mixed_adapter
    try:
        require_mixed_adapter(protocol.get('mixed'), device=device)
        return dict(ready=True, status='configured')
    except (NotImplementedError, ValueError, ImportError, OSError) as error:
        return dict(ready=False, status='requires_author_adapter', reason=str(error))
