"""Train/frozen evaluation entry points for the reviewed author-code adapter."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import pickle
import random
import time

import numpy as np

from algos.mixed_author.protocol import atomic_json, canonical_hash, sha


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    Path(path).mkdir(parents=True, exist_ok=True)
    os.chdir(str(path))
    try:
        yield
    finally:
        os.chdir(str(previous))


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rng_state():
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def save_checkpoint(path, state):
    temporary = Path(path).with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(state, stream, protocol=4)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_checkpoint(path):
    # Only adapter-created local checkpoints from the frozen plan are accepted.
    with Path(path).open('rb') as stream:
        return pickle.load(stream)


def epoch_directory(output, epoch):
    attempt = 1
    while True:
        path = output / 'epochs' / ('{:04d}-attempt-{:04d}'.format(epoch, attempt))
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            attempt += 1


def metadata(protocol):
    return dict(protocol_version='original-v1', protocol_sha256=canonical_hash(protocol),
                metric_schema=protocol['metric_schema'], reward_version=protocol['reward_version'],
                implementation_revision=protocol['implementation_revision'], variant='mixed',
                algorithm='Rainbow DQN', method_label='Wang author-code adaptation (mechanism on)',
                execution=protocol['mixed']['execution'], mechanism='flexible',
                source_revision=protocol['mixed']['source_revision'])


class MixedAdapter:
    def __init__(self, spec, device='cpu'):
        if device != 'cpu' and device != 'cuda':
            raise ValueError('Use cpu or cuda (select a GPU with CUDA_VISIBLE_DEVICES)')
        self.spec, self.device = spec, device

    def train(self, protocol, scene, seed, output, device=None, resume=False):
        from algos.mixed_author.learner import AuthorLearner
        from algos.mixed_author.env_adapter import create_environment
        from algos.p5_metrics import PhysicalObserver, audit_physical
        from algos.journal_io import JournalWriter
        from tensorboard_live import ScalarWriter
        from training_progress import TrainingProgress
        from algos.transition_credit import training_epoch
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'result.json').exists():
            raise FileExistsError('Completed training is immutable: ' + str(output))
        checkpoint = output / 'checkpoint.pkl'
        if checkpoint.exists() != resume:
            raise ValueError('Use --resume only for an existing epoch checkpoint')
        seed_all(seed)
        agent = AuthorLearner(device or self.device, seed)
        saved = load_checkpoint(checkpoint) if resume else None
        if saved and (saved['protocol_sha256'] != canonical_hash(protocol) or saved['seed'] != seed):
            raise ValueError('Resume checkpoint protocol/seed mismatch')
        hp = protocol['online']
        history = saved['history'] if saved else []
        first_epoch = saved['epoch'] + 1 if saved else 1
        if saved:
            agent.restore(saved['learner'])
        started = time.monotonic()
        with working_directory(output / 'work'), TrainingProgress(output, hp['decision_steps']) as progress:
            bridge = create_environment(scene, seed, execution=self.spec['execution'])
            try:
                if saved:
                    restore_rng(saved['rng'])
                    progress.update(agent.decisions, policy_updates=agent.updates, episode=saved['epoch'])
                # Export inherited defaults as well as the actual model, not just hiddens.
                (output / 'effective-rllib-config.json').write_text(
                    json.dumps(agent.config, indent=2, default=str), encoding='utf-8')
                (output / 'network.txt').write_text(str(agent.policy.model), encoding='utf-8')
                # One continuous run per invocation, not 200 separate Epoch runs.
                # Resume gets its own attempt so rolled-back partial telemetry is
                # never silently merged with the recovered trajectory.
                tensorboard_directory = (Path(self.spec['tensorboard_root']) / ('mixed-' + str(seed)) /
                                         ('attempt-' + str(time.time_ns())))
                for epoch in range(first_epoch, hp['episodes'] + 1):
                    directory = epoch_directory(output, epoch)
                    writer = ScalarWriter(tensorboard_directory)
                    observer = PhysicalObserver(directory / 'physical.jsonl', compression='gzip')
                    journal = JournalWriter(directory / 'actions.jsonl', 'gzip')
                    bridge.env.config['physical_observer'] = observer
                    progress.stage('training', 'Author DQN epoch {}/{}'.format(epoch, hp['episodes']), episode=epoch)
                    total_reward = physical_total = 0.0
                    overrides = transitions = 0
                    last_update = None
                    try:
                        training_epoch(bridge.env, scene, epoch - 1, seed)
                        states = bridge.reset()
                        for index in range(hp['episode_decisions']):
                            idle = 0
                            while not states:
                                if idle >= 1000 or bridge.env.sumo_interface.tc.simulation.getMinExpectedNumber() == 0:
                                    raise RuntimeError('No author agent within bounded idle wait')
                                states, _, _, _, _ = bridge.step()
                                idle += 1
                            actions = agent.actions(states, explore=True)
                            next_active, rewards, terminals, next_states, commands = bridge.step(actions)
                            agent.record(states, actions, rewards, next_states, terminals,
                                         epoch_end=index == hp['episode_decisions'] - 1)
                            update = agent.update()
                            if update is not None:
                                last_update = update
                                for key, value in update.items():
                                    if value is not None:
                                        writer.add_scalar('training/' + key, value, agent.decisions)
                            journal.write(json.dumps(dict(decision_steps=agent.decisions,
                                                          simulation_step=bridge.env.env_step, actions=commands),
                                                     allow_nan=False) + '\n')
                            total_reward += sum(rewards.values())
                            physical_total += sum(row['physical_reward'] for row in commands.values())
                            overrides += sum(row['shield_override'] for row in commands.values())
                            transitions += len(actions)
                            states = next_active
                            progress.update(agent.decisions, policy_updates=agent.updates,
                                            simulation_step=bridge.env.env_step, episode=epoch)
                        metrics = observer.metrics.summary()
                        for key, value in metrics.items():
                            if isinstance(value, (int, float)) and value is not None:
                                writer.add_scalar('physical/' + key, value, epoch)
                        for key, value in dict(author_reward_sum=total_reward, physical_reward_sum=physical_total,
                                               shield_overrides=overrides, agent_transitions=transitions,
                                               epsilon=agent.epsilon()).items():
                            writer.add_scalar('epoch/' + key, value, epoch)
                        writer.flush()
                    finally:
                        observer.close()
                        journal.close()
                        bridge.env.config['physical_observer'] = None
                        writer.close()
                    if audit_physical(directory / 'physical.jsonl') != metrics:
                        raise ValueError('Training physical audit mismatch')
                    record = dict(epoch=epoch, decision_steps=agent.decisions, agent_steps=agent.agent_steps,
                                  policy_updates=agent.updates, target_updates=agent.target_updates,
                                  epsilon=agent.epsilon(), author_reward_sum=total_reward,
                                  physical_reward_sum=physical_total, agent_transitions=transitions,
                                  shield_overrides=overrides, metrics=metrics, losses=last_update,
                                  tensorboard_directory=str(tensorboard_directory),
                                  directory=str(directory.relative_to(output)))
                    if scene.get('train_schedule'):
                        record.update(traffic=scene['train_schedule'][epoch - 1]['scenario_id'],
                                      simulation_seed=bridge.env.sumo_interface.seed)
                    atomic_json(directory / 'summary.json', record)
                    # Epoch-boundary resume: replay, optimizer, target, exploration and RNG.
                    history.append(record)
                    save_checkpoint(checkpoint, dict(epoch=epoch, seed=seed, protocol_sha256=canonical_hash(protocol),
                                                     learner=agent.state(), rng=rng_state(), history=history))
                    atomic_json(output / 'training-summary.json', history)
                    print('mixed seed={} epoch={} decisions={} updates={} sim_steps={}'.format(
                        seed, epoch, agent.decisions, agent.updates, metrics['simulation_steps']), flush=True)
                if agent.decisions != hp['decision_steps']:
                    raise ValueError('Author collection overshot/undershot frozen decision budget')
                result = dict(metadata(protocol), completed=True, seed=seed, decision_steps=agent.decisions,
                              agent_steps=agent.agent_steps, policy_updates=agent.updates,
                              target_updates=agent.target_updates, sac_updates=0, ppo_updates=0, risk_updates=0,
                              checkpoint_files={'checkpoint.pkl': sha(checkpoint)},
                              completed_epochs=len(history), elapsed_this_attempt_seconds=time.monotonic() - started)
                atomic_json(output / 'result.json', result)
                progress.complete()
            finally:
                bridge.env.close()

    def evaluate(self, protocol, scene, seed, model_dir, output, device=None):
        from algos.mixed_author.learner import AuthorLearner
        from algos.mixed_author.env_adapter import create_environment
        from algos.p5_metrics import PhysicalObserver, audit_physical
        from algos.journal_io import JournalWriter, journal_digest_size, journal_path
        from tensorboard_live import ScalarWriter, log_episode
        output, model_dir = Path(output).resolve(), Path(model_dir).resolve()
        if output.exists():
            raise FileExistsError('Frozen test outputs must be new: ' + str(output))
        completed = json.loads((model_dir / 'result.json').read_text(encoding='utf-8'))
        checkpoint = model_dir / 'checkpoint.pkl'
        before = sha(checkpoint)
        if (not completed['completed'] or completed['seed'] != seed or
                completed['decision_steps'] != protocol['online']['decision_steps'] or completed['protocol_sha256'] != canonical_hash(protocol)
                or completed['checkpoint_files']['checkpoint.pkl'] != before):
            raise ValueError('Frozen final-budget checkpoint evidence mismatch')
        seed_all(seed)
        agent = AuthorLearner(device or self.device, seed)
        agent.restore(load_checkpoint(checkpoint)['learner'], training=False)
        # Preserve actual model/target weights for a post-evaluation immutability check.
        weights_before = pickle.dumps(agent.policy.get_weights(), protocol=4)
        output.mkdir(parents=True, exist_ok=False)
        observer = PhysicalObserver(output / 'physical.jsonl', compression='gzip')
        journal = JournalWriter(output / 'actions.jsonl', 'gzip')
        writer = ScalarWriter(Path(self.spec['tensorboard_root']) / ('test-mixed-' + str(seed)))
        bridge = None
        total_reward = physical_total = calls = overrides = 0
        with working_directory(output / 'work'):
            try:
                bridge = create_environment(scene, seed, observer, self.spec['execution'])
                states = bridge.reset()
                horizon = scene.get('evaluation_steps', protocol['evaluation']['simulation_steps'])
                if bridge.env.env_step > horizon:
                    raise RuntimeError('Reset exceeded fixed physical evaluation horizon')
                while bridge.env.env_step < horizon:
                    actions = agent.actions(states, explore=False)
                    states, rewards, _, _, commands = bridge.step(actions)
                    calls += bool(actions)
                    total_reward += sum(rewards.values())
                    physical_total += sum(row['physical_reward'] for row in commands.values())
                    overrides += sum(row['shield_override'] for row in commands.values())
                    journal.write(json.dumps(dict(simulation_step=bridge.env.env_step, actions=commands),
                                             allow_nan=False) + '\n')
                metrics = observer.metrics.summary()
                if metrics['simulation_steps'] != horizon:
                    raise ValueError('Evaluation must include reset and idle physical steps')
            finally:
                if bridge is not None:
                    bridge.env.close()
                observer.close()
                journal.close()
                writer.close()
        if sha(checkpoint) != before or pickle.dumps(agent.policy.get_weights(), protocol=4) != weights_before:
            raise ValueError('Frozen checkpoint or evaluation policy weights changed')
        if audit_physical(output / 'physical.jsonl') != metrics:
            raise ValueError('Frozen test physical audit mismatch')
        # Publish all cumulative curves, including startup/idle, from physical journal.
        from algos.p5_metrics import PhysicalMetrics
        from algos.journal_io import open_journal
        writer = ScalarWriter(Path(self.spec['tensorboard_root']) / ('test-mixed-' + str(seed)))
        try:
            cumulative = PhysicalMetrics()
            with open_journal(output / 'physical.jsonl', text=True) as stream:
                for line in stream:
                    cumulative.add(json.loads(line))
                    log_episode(writer, cumulative.summary(), cumulative.steps)
        finally:
            writer.close()
        result = dict(metadata(protocol), completed=True, evaluation_seed=seed, density=scene.get('density', 'nominal'),
                      scenario_id=scene['scenario_id'], checkpoint_sha256=before,
                      policy_updates=0, sac_updates=0, ppo_updates=0, risk_updates=0,
                      metrics=metrics, requested_batches=calls, shield_overrides=overrides,
                      author_reward_sum=total_reward, physical_reward_sum=physical_total,
                      physical_sha256=journal_digest_size(output / 'physical.jsonl')[0],
                      physical_file=journal_path(output / 'physical.jsonl').name,
                      physical_storage_sha256=sha(journal_path(output / 'physical.jsonl')))
        atomic_json(output / 'result.json', result)


def create_adapter(spec, device='cpu'):
    return MixedAdapter(spec, device)
