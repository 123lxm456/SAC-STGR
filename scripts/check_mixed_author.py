"""Short functional SUMO check, never formal training or a performance test.

Uses an untrained real author policy, no gradient updates, only 128 physical
steps by default, and writes exclusively to a new tmp directory.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src/sac_rwb'), str(ROOT / 'scripts')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--execution', choices=('common', 'author'), default='common')
    args = parser.parse_args()
    if not 100 <= args.steps <= 256:
        parser.error('Functional checks must use 100..256 physical steps')
    from run_mixed_comparison import preflight
    from algos.mixed_author.protocol import prepare, atomic_json
    from algos.mixed_author.adapter import seed_all, working_directory
    from algos.mixed_author.learner import AuthorLearner
    from algos.mixed_author.env_adapter import create_environment
    from algos.p5_metrics import PhysicalObserver, audit_physical
    runtime = preflight('cpu')
    ROOT.joinpath('tmp').mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='mixed-functional-', dir=str(ROOT / 'tmp')))
    plan = prepare(directory / 'plan', execution=args.execution)
    seed_all(11)
    import torch
    torch.set_num_threads(1)
    agent = AuthorLearner('cpu', 11)
    before = pickle.dumps(agent.policy.get_weights(), protocol=4)
    observer = PhysicalObserver(directory / 'physical.jsonl', compression='gzip')
    bridge = None
    batches = transitions = overrides = 0
    try:
        with working_directory(directory / 'work'):
            bridge = create_environment(plan['scenarios']['train'], 11, observer, args.execution)
            states = bridge.reset()
            reset_steps = bridge.env.env_step
            if reset_steps >= args.steps:
                raise RuntimeError('Functional horizon too short for first control observation')
            with (directory / 'actions.jsonl').open('x', encoding='utf-8') as journal:
                while bridge.env.env_step < args.steps:
                    actions = agent.actions(states, explore=False)
                    states, rewards, terminals, replay_next, commands = bridge.step(actions)
                    if set(actions) != set(rewards) or set(actions) != set(replay_next):
                        raise AssertionError('Lost author transitions')
                    batches += bool(actions)
                    transitions += len(actions)
                    overrides += sum(row['shield_override'] for row in commands.values())
                    journal.write(json.dumps(dict(step=bridge.env.env_step, actions=commands), allow_nan=False) + '\n')
                    if args.execution == 'common' and any(abs(row['executed_acceleration']) > 3 for row in commands.values()):
                        raise AssertionError('Common actuator contract violated')
            measured = observer.metrics.summary()
    finally:
        if bridge is not None:
            bridge.env.close()
        observer.close()
    if (audit_physical(directory / 'physical.jsonl') != measured or measured['simulation_steps'] != args.steps
            or measured['group_time_samples'] != 32 * args.steps or transitions == 0
            or agent.updates != 0 or pickle.dumps(agent.policy.get_weights(), protocol=4) != before):
        raise AssertionError('Functional fixed-step/metric/frozen-policy invariant failed')
    evidence = dict(passed=True, purpose='functional only; untrained policy; not traffic performance evidence',
                    runtime=runtime, reset_steps=reset_steps, physical_steps=args.steps,
                    execution=args.execution, requested_batches=batches, agent_transitions=transitions,
                    shield_overrides=overrides, policy_updates=0, metrics=measured)
    atomic_json(directory / 'verification.json', evidence)
    print('FUNCTIONAL CHECK PASSED: ' + str(directory / 'verification.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
