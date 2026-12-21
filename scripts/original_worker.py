"""System references for original-v1, sharing the physical evaluation contract."""

from contextlib import ExitStack
import json
from pathlib import Path
import time
import numpy as np

from algos.p5_experiment import seed_all, write_json, make_directory
from algos.p5_metrics import PhysicalObserver, audit_physical
from algos.p4_data import sha_file
from algos.journal_io import journal_digest_size, journal_path
from algos.system_baselines import PPOAgent, PPONumericalError, FCFSController, require_mixed_adapter
from core.runtime import wait_for_observation
from Env import Env
from reward_logging import RewardRecorder, reward_components
from training_progress import TrainingProgress
from algos.transition_credit import CollisionCredit, begin_credit, dispatch, training_epoch


def system_config(scene, seed, observer, horizon, reward_version="physical-progress-v3"):
    from p5_worker import env_config
    config = env_config(scene, seed, None, observer=observer, horizon=horizon)
    config.update(use_safety_predictor=False, reward_version=reward_version)
    return config


def ppo_agent(protocol, device):
    hp = {key: value for key, value in protocol['ppo'].items() if key != 'rollout_decisions'}
    return PPOAgent(device=device, **hp)


def update_ppo(agent, output, steps, seed):
    try:
        return agent.update()
    except PPONumericalError:
        # Write just one failure snapshot; no periodic checkpoints or skipped updates.
        try:
            import torch
            context, snapshot = agent.failure_evidence()
            context.update(decision_steps=steps, seed=seed)
            torch.save(snapshot, str(output / 'ppo-failure.pth'))
            write_json(output / 'ppo-failure.json', context)
            print('PPO numerical evidence saved: ' + str(output / 'ppo-failure.json'), flush=True)
        except Exception as diagnostic_error:
            print('Could not save PPO failure evidence: ' + str(diagnostic_error), flush=True)
        raise


def train_ppo(protocol, scene, seed, output, device, tensorboard_root=None):
    seed_all(seed)
    hp = protocol['online']
    compression = protocol.get('storage', {}).get('journal_compression', 'gzip')
    agent = ppo_agent(protocol, device)
    started = time.monotonic()
    updates = steps = 0
    actor_initial = output / 'actor-initial.pth'
    agent.save(actor_initial)
    env = observer = None
    with TrainingProgress(output, hp['decision_steps']) as progress, ExitStack() as cleanup:
        rewards = RewardRecorder(output / 'rewards.jsonl', compression='gzip')
        cleanup.callback(rewards.close)
        telemetry = (output / 'training.jsonl').open('x', encoding='utf-8')
        cleanup.callback(telemetry.close)
        writer = None
        directory = None
        if tensorboard_root is not None:
            from tensorboard_live import ScalarWriter
            directory = Path(tensorboard_root) / output.parents[2].name / ('ppo-' + str(seed))
            make_directory(directory, new=True)
            writer = ScalarWriter(directory)
            cleanup.callback(writer.close)
        progress.stage('starting_sumo', 'Starting no-risk PPO on the common traffic scenario')
        env = Env(system_config(scene, seed, None, hp['episode_decisions'], protocol.get('reward_version', 'physical-progress-v3')))
        cleanup.callback(env.close)
        credit = None
        if protocol.get('profile') == 'stgr-v2':
            credit = CollisionCredit(**hp['credit'])
            env.config['collision_credit'] = credit
        episode = 0
        try:
            while steps < hp['decision_steps']:
                observer = PhysicalObserver(output / ('physical-episode-{:04d}.jsonl'.format(episode)),
                                            compression=compression)
                env.config['physical_observer'] = observer
                progress.stage('resetting', 'Resetting common training scenario', episode=episode + 1)
                before = rewards.summary()
                training_epoch(env, scene, episode, seed)
                state, _ = env.reset()
                for _ in range(min(hp['episode_decisions'], hp['decision_steps'] - steps)):
                    state = wait_for_observation(env, state)
                    sampled, information = agent.sample_actions(list(state.values()))
                    normalized = dict(zip(state, sampled))
                    policy_info = {key: {name: values[index] for name, values in information.items()}
                                   for index, key in enumerate(state)}
                    actions = {key: float(value) * env.max_acc for key, value in normalized.items()}
                    contexts = {key: (episode, env.risk_history_context(key)) for key in state}
                    costs = begin_credit(env, actions)
                    next_state, reward, dones, _, _, following = env.step(actions, {key: 0.0 for key in state})

                    def commit(values, parts, states=state, commands=normalized, after=following,
                               terminal=dones, ids=contexts, info=policy_info,
                               index=steps + 1, number=episode + 1):
                        rewards.record(values, index, number, parts)
                        for key, value in values.items():
                            agent.record(states[key], commands[key], value, after[key],
                                         bool(terminal.get(key, False)), ids[key], policy_info=info[key])

                    dispatch(env, costs, reward, reward_components(env, reward), commit)
                    state = {key: value for key, value in next_state.items() if not dones.get(key, False)}
                    steps += 1
                    if steps % protocol['ppo']['rollout_decisions'] == 0 or steps == hp['decision_steps']:
                        if credit is not None:
                            credit.flush(env.env_step, final=True)
                        losses = update_ppo(agent, output, steps, seed)
                        updates += losses['updates']
                        row = dict(decision_steps=steps, ppo_updates=updates, losses=losses,
                                   sac_updates=0, risk_updates=0)
                        telemetry.write(json.dumps(row, allow_nan=False) + '\n')
                        telemetry.flush()
                        if writer is not None:
                            if losses.get('policy_loss') is not None:
                                writer.add_scalar('loss/ppo_policy', losses['policy_loss'], steps)
                            if losses.get('value_loss') is not None:
                                writer.add_scalar('loss/ppo_value', losses['value_loss'], steps)
                            writer.add_scalar('training/ppo_updates', updates, steps)
                            if losses.get('gradient_norm_max') is not None:
                                writer.add_scalar('training/ppo_gradient_norm_max', losses['gradient_norm_max'], steps)
                            writer.add_scalar('training/ppo_kl_early_stop', int(losses['kl_early_stop']), steps)
                            if losses.get('stopped_kl') is not None:
                                writer.add_scalar('training/ppo_stopped_kl', losses['stopped_kl'], steps)
                            writer.flush()
                    progress.update(steps, episode=episode + 1, simulation_step=env.env_step,
                                    ppo_updates=updates, sac_updates=0, risk_updates=0)
                # Never carry GAE across a SUMO reset, even for a short final rollout.
                if agent.rollout:
                    losses = update_ppo(agent, output, steps, seed)
                    updates += losses['updates']
                    telemetry.write(json.dumps(dict(decision_steps=steps, ppo_updates=updates,
                                                     losses=losses)) + '\n')
                    telemetry.flush()
                metrics = observer.metrics.summary()
                write_json(output / ('metrics-episode-{:04d}.json'.format(episode)), metrics)
                reward_summary = rewards.episode_summary(before, episode + 1, steps)
                if credit is not None:
                    reward_summary.update(training_reward=protocol['training_reward'],
                                          traffic=scene['train_schedule'][episode]['scenario_id'],
                                          simulation_seed=env.sumo_interface.seed)
                write_json(output / ('reward-episode-{:04d}.json'.format(episode)), reward_summary)
                if writer is not None:
                    from tensorboard_live import log_episode, log_reward
                    log_episode(writer, metrics, episode + 1)
                    log_reward(writer, reward_summary)
                    writer.flush()
                observer.close()
                observer = None
                episode += 1
            progress.stage('saving', 'Saving final PPO policy at the fixed action budget')
            checkpoint = output / 'actor.pth'
            agent.save(checkpoint)
        finally:
            if observer is not None:
                observer.close()
        # Close resources before a completed result/status is published.
        cleanup.close()
        report = dict(completed=True, variant='ppo', seed=seed, protocol_version='original-v1',
                      reward_version=protocol.get('reward_version', 'physical-progress-v3'), decision_steps=steps,
                      ppo_updates=updates, sac_updates=0, risk_updates=0,
                      actor_sha256=sha_file(checkpoint), initial_actor_sha256=sha_file(actor_initial),
                      policy_parameter_count=sum(p.numel() for p in agent.actor.parameters()) + agent.log_std.numel(),
                      critic_parameter_count=sum(p.numel() for p in agent.critic.parameters()),
                      risk_parameter_count=0,
                      network_config=agent.network_config, initialized_from_scratch=True,
                      storage_configuration=protocol.get('storage', {}),
                      effective_journal_storage=dict(physical=compression, rewards='gzip',
                                                     risk=None, replay=None),
                      training_seconds=time.monotonic() - started, rewards=rewards.summary())
        if directory is not None:
            report['tensorboard_logdir'] = str(directory.resolve())
        if protocol.get('metric_schema'):
            from experiment_plan import protocol_hash
            report.update(metric_schema=protocol['metric_schema'], implementation_revision=protocol['implementation_revision'],
                          protocol_sha256=protocol_hash(protocol))
        if credit is not None:
            report['training_reward'] = protocol['training_reward']
            report['collision_credit'] = dict(credit.stats)
        write_json(output / 'result.json', report)
        progress.complete()


class ControllerObserver:
    def __init__(self, observer, controller):
        self.observer, self.controller = observer, controller

    def step(self, env, sim_res):
        self.observer.step(env, sim_res)
        if self.controller is not None:
            self.controller.observe(env, sim_res)


def evaluate_system(protocol, scene, variant, seed, model_dir, output, device):
    seed_all(seed)
    controller = agent = None
    checkpoint = trained = None
    if variant == 'ppo':
        trained = json.loads((model_dir / 'result.json').read_text(encoding='utf-8'))
        if (not trained.get('completed') or trained.get('variant') != 'ppo'
                or trained.get('protocol_version') != 'original-v1'
                or trained.get('decision_steps') != protocol['online']['decision_steps']
                or not trained.get('ppo_updates')):
            raise ValueError('PPO evaluation requires complete original-v1 PPO training')
        if protocol.get('metric_schema'):
            from experiment_plan import protocol_hash
            if trained.get('protocol_sha256') != protocol_hash(protocol):
                raise ValueError('Historical PPO protocol cannot enter the current metric/reward revision')
        checkpoint = model_dir / 'actor.pth'
        if sha_file(checkpoint) != trained['actor_sha256']:
            raise ValueError('Frozen PPO checkpoint changed after training')
        agent = ppo_agent(protocol, device)
        agent.load(checkpoint)
    elif variant == 'fcfs':
        controller = FCFSController(scene['network'])
    else:
        raise ValueError('Unknown common system reference: ' + variant)
    horizon = scene.get('evaluation_steps', protocol['evaluation']['simulation_steps'])
    compression = protocol.get('storage', {}).get('journal_compression', 'gzip')
    observer = PhysicalObserver(output / 'physical.jsonl', compression=compression)
    calls = 0
    inference_seconds = 0.0
    with ExitStack() as cleanup:
        cleanup.callback(observer.close)
        rewards = RewardRecorder(output / 'rewards.jsonl', compression='gzip')
        cleanup.callback(rewards.close)
        env = Env(system_config(scene, seed, ControllerObserver(observer, controller), horizon, protocol.get('reward_version', 'physical-progress-v3')))
        cleanup.callback(env.close)
        state, _ = env.reset()
        if env.env_step > horizon:
            raise ValueError('Reset exceeded fixed evaluation horizon')
        while env.env_step < horizon:
            if not state:
                state, _, _, _, _, _ = env.step()
                continue
            started = time.monotonic()
            if controller is not None:
                actions = controller.actions(env, state)
            else:
                if agent.device.type == 'cuda':
                    import torch
                    torch.cuda.synchronize(agent.device)
                values = agent.select_action(list(state.values()), deterministic=True)
                actions = {key: float(value) * env.max_acc for key, value in zip(state, values)}
                if agent.device.type == 'cuda':
                    torch.cuda.synchronize(agent.device)
            inference_seconds += time.monotonic() - started
            calls += 1
            state, reward, dones, _, _, _ = env.step(actions, {key: 0.0 for key in state})
            rewards.record(reward, rewards.decisions + 1, 1, reward_components(env, reward))
            state = {key: value for key, value in state.items() if not dones.get(key, False)}
    metrics = audit_physical(output / 'physical.jsonl')
    if metrics != observer.metrics.summary() or metrics['simulation_steps'] != horizon:
        raise ValueError('System reference physical audit/horizon mismatch')
    if checkpoint is not None and sha_file(checkpoint) != trained['actor_sha256']:
        raise ValueError('Frozen PPO checkpoint changed during evaluation')
    write_json(output / 'result.json', dict(
        completed=True, variant=variant, protocol_version='original-v1', evaluation_seed=seed,
        density=scene['density'], scenario_id=scene['scenario_id'],
        actor_sha256=sha_file(checkpoint) if checkpoint is not None else None,
        sac_updates=0, ppo_updates=0, risk_updates=0, metrics=metrics, rewards=rewards.summary(),
        inference=dict(calls=calls, total_end_to_end_ms=1000 * inference_seconds,
                       mean_end_to_end_ms_per_batch=1000 * inference_seconds / calls if calls else None),
        physical_sha256=journal_digest_size(output / 'physical.jsonl')[0],
        physical_file=journal_path(output / 'physical.jsonl').name,
        physical_storage_sha256=sha_file(journal_path(output / 'physical.jsonl')),
        **revision_metadata(protocol)))


def revision_metadata(protocol):
    if not protocol.get('metric_schema'):
        return {}
    from experiment_plan import protocol_hash
    return dict(metric_schema=protocol['metric_schema'], implementation_revision=protocol['implementation_revision'],
                protocol_sha256=protocol_hash(protocol), reward_version=protocol['reward_version'])


def run_system(args, plan):
    protocol = plan['protocol']
    if args.variant == 'mixed':
        adapter = require_mixed_adapter(protocol.get('mixed'), device=args.device)
        # Until an author adapter is supplied this fails before reserving output.
        make_directory(args.output, new=True)
        if args.mode == 'train':
            adapter.train(protocol, plan['scenarios']['train'], args.seed, args.output, args.device)
        else:
            adapter.evaluate(protocol, plan['scenarios']['test-' + args.density], args.seed,
                             args.model_dir, args.output, args.device)
        from summarize_experiments import audit_result
        audit_result(args.output, 'mixed', args.mode, protocol, plan['scenarios']['test-nominal']['scenario_id'])
        return
    if args.variant == 'fcfs' and args.mode != 'evaluate':
        raise ValueError('FCFS is a rule reference and has no training experiment')
    if args.mode == 'evaluate' and args.variant == 'ppo' and args.model_dir is None:
        raise ValueError('PPO evaluation requires --model-dir')
    make_directory(args.output, new=True)
    if args.mode == 'train':
        return train_ppo(protocol, plan['scenarios']['train'], args.seed, args.output,
                         args.device, tensorboard_root=args.tensorboard_root)
    return evaluate_system(protocol, plan['scenarios']['test-' + args.density], args.variant,
                           args.seed, args.model_dir, args.output, args.device)
