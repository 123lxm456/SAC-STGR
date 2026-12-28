"""Isolated P5 worker. Invoked by accept_p5.py; no SSH or historical writes."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.p5_experiment import seed_all, write_json, fit_offline, load_corpus, balanced_update, corpus_fingerprint, make_directory
from algos.ablation_models import worker_predictor as legacy_predictor
from algos.experiment_scope import ABLATION_PROFILE
from algos.online_risk import OnlineRiskRuntime
from algos.horizon_risk import HorizonRiskBuffer
from algos.p4_data import sha_file
from algos.p5_metrics import PhysicalObserver, audit_physical
from core.runtime import wait_for_observation
from sac.SAC import SAC_countinuous
from sac.utils import Actor
from Env import Env
from algos.main_risk import NaturalWindowBuffer, prior_weighted_update, risk_weight, risk_reward_signal
from training_progress import TrainingProgress
from algos.transition_credit import CollisionCredit, begin_credit, dispatch, training_epoch
from algos.journal_io import journal_digest_size, journal_path
from reward_logging import RewardRecorder, reward_components
from algos.risk_optimization import (REVISION as RISK_REVISION, MODE as RISK_MODE,
                                     RetainedRiskBuffer, centered_risk_signal,
                                     isolated_balanced_update)


def worker_predictor(variant, protocol):
    if protocol.get('risk_v3') and variant in protocol['risk_variants']:
        from algos.v3_risk import predictor
        return predictor(variant)
    return legacy_predictor(variant, protocol)


def env_config(scene, seed, predictor, collector=None, observer=None, horizon=1000):
    return dict(metric_schema=scene.get('metric_schema'), junction_list=['229', '499', '332', '334'], spawn_rl_prob={},
                probablity_RL=1.0, cfg=scene['config'], map_xml=scene['network'], render=False,
                max_episode_steps=horizon, max_reset_wait_steps=min(1000, horizon),
                conflict_mechanism='flexible',
                traffic_light_program={'disable_state': 'G', 'disable_light_start': 0},
                use_safety_predictor=True, sumo_seed=seed, risk_predictor=predictor,
                risk_event_collector=collector, physical_observer=observer)


def train(protocol, scene, variant, seed, output, device, tensorboard_root=None):
    with TrainingProgress(output, protocol['online']['decision_steps']) as progress:
        _train(protocol, scene, variant, seed, output, device, tensorboard_root, progress)
        progress.complete()


def _train(protocol, scene, variant, seed, output, device, tensorboard_root, progress):
    started = time.monotonic()
    seed_all(seed)
    predictor = worker_predictor(variant, protocol).to(device)
    hp = protocol['online']
    v3 = protocol.get('risk_v3') if variant in ('m1', 'a_b', 'b0') else None
    if v3:
        from algos.v3_risk import DiagnosticBuffer, shape
        from collections import Counter
        interval = Counter()
    joint = protocol.get('profile') in ('m1-fcfs-ppo-200-v1', ABLATION_PROFILE, 'stgr-v2')
    optimized = joint or protocol.get('implementation_revision') == RISK_REVISION
    original = protocol.get('version') == 'original-v1'
    modern = protocol.get('version') in ('main-v3', 'original-v1')
    storage = dict(journal_compression='gzip', replay_storage='memmap') if modern else {}
    storage.update(protocol.get('storage', {}) if modern else {})
    compression = storage.get('journal_compression')
    buffer_class = RetainedRiskBuffer if optimized else NaturalWindowBuffer if modern else HorizonRiskBuffer
    if joint:
        from algos.joint_risk import JointRiskBuffer
        buffer_class = DiagnosticBuffer if v3 else JointRiskBuffer
    collector = buffer_class(output / 'online-data', dict(
        split='train', scenario_id=scene['scenario_id'], seed=seed, run_id=str(output),
        behavior='online shared SAC; from scratch', frozen_risk_model=False,
        allowed_route_hashes=scene['route_hashes'],
        **({'passive_distance': hp['passive_distance'], 'missing_action': -6.}
           if protocol.get('profile') == 'stgr-v2' else {})), max_size=10000, compression='xz' if compression else None,
        **({'sampling_seed': seed + 104729} if optimized else {})) if not (original and variant == 's0') else None
    if collector is not None:
        predictor.buffer = collector
    runtime = OnlineRiskRuntime(predictor, device) if collector is not None else None
    if modern and hasattr(predictor, 'optimizer'):
        for group in predictor.optimizer.param_groups:
            group['lr'] = hp['risk_lr']
    # Different risk networks consume different numbers of random draws.
    # Reset before constructing SAC to pair the initial actor across groups.
    seed_all(seed)
    agent = None
    actor_initial = output / 'actor-initial.pth'
    env = None
    steps = sac_updates = risk_updates = risk_attempts = 0
    completed = False
    telemetry = None
    observer = None
    writer = None
    tensorboard_dir = None
    reward_log = None
    risk_score_sum = risk_score_count = risk_score_high = 0
    try:
        reward_log = RewardRecorder(output / 'rewards.jsonl', compression='gzip')
        agent = SAC_countinuous(state_dim=98, action_dim=1, net_width=256, dvc=torch.device(device),
                               gamma=.99, a_lr=3e-4, c_lr=3e-4, batch_size=256,
                               alpha=.12, adaptive_alpha=True,
                               updates_per_trigger=hp.get('sac_updates_per_trigger', 5), stable_updates=joint,
                               replay_storage=storage.get('replay_storage', 'device'),
                               replay_directory=output / 'replay-cache')
        torch.save(agent.actor.state_dict(), str(actor_initial))
        telemetry = (output / 'training.jsonl').open('x', encoding='utf-8') if modern else None
        if modern and tensorboard_root is not None:
            from tensorboard_live import ScalarWriter, log_training, log_episode
            tensorboard_dir = Path(tensorboard_root) / output.parents[2].name / (variant + '-' + str(seed))
            make_directory(tensorboard_dir, new=True)
            writer = ScalarWriter(tensorboard_dir)
        config = env_config(scene, seed, predictor, collector, horizon=hp['episode_decisions'])
        if original and variant == 's0':
            config['use_safety_predictor'] = False
        if modern:
            config['reward_version'] = protocol.get('reward_version', 'physical-progress-v3')
        progress.stage('starting_sumo', 'Starting SUMO environment; decision steps have not started')
        credit = None
        if protocol.get('profile') == 'stgr-v2':
            credit = CollisionCredit(**hp['credit'])
            config.update(collision_credit=credit, passive_distance=hp['passive_distance'])
        env = Env(config)
        episode = 0
        while steps < hp['decision_steps']:
            reward_start = reward_log.summary()
            epoch_risk_losses = []
            if collector is not None:
                collector.start_episode(episode)
            if modern:
                observer = PhysicalObserver(output / ('physical-episode-{:04d}.jsonl'.format(episode)),
                                            compression=compression)
                env.config['physical_observer'] = observer
            progress.stage('resetting', 'Resetting SUMO and waiting for controllable vehicles', episode=episode + 1)
            training_epoch(env, scene, episode, seed)
            state, _ = env.reset()
            for _ in range(min(hp['episode_decisions'], hp['decision_steps'] - steps)):
                state = wait_for_observation(env, state)
                reward_risk_updates = risk_updates
                normalized = agent.select_action(list(state.values()), deterministic=False).reshape(-1)
                if joint and steps < hp['learning_starts']:
                    normalized = np.random.uniform(-1, 1, len(state)).astype(np.float32)
                actions = dict(zip(state, normalized * env.max_acc))
                normalized = dict(zip(state, normalized))
                scores = runtime.score(env, state, actions) if runtime is not None else {key: 0.0 for key in state}
                if modern and collector is not None:
                    weight = risk_weight(risk_updates, hp['risk_minimum_updates'], hp['risk_ramp_updates'])
                    if variant != 's0':
                        risk_score_sum += sum(scores.values())
                        risk_score_count += len(scores)
                        risk_score_high += sum(value >= 0.5 for value in scores.values())
                    prior = max(collector.prevalence, hp.get('risk_positive_prior_floor', 0.0)) \
                        if collector is not None else 0.0
                    scores = {key: weight * (centered_risk_signal(value) if optimized else
                                            risk_reward_signal(value, prior))
                              for key, value in scores.items()}
                    if joint:
                        from algos.joint_risk import prior_probability
                        p = collector.smoothed_prior
                        raw = {key: collector.staged[env.convert_virtual_id_to_real_id(key)]['score'] for key in state}
                        if v3:
                            scores, stats = shape(raw, p, weight, v3)
                            collector.costs.extend(3. * value for value in scores.values())
                            interval.update(stats)
                            for key, value in raw.items():
                                interval['score_bin_{}'.format(min(9, int(value * 10)))] += 1
                                action = actions[key]
                                interval['braking' if action < 0 else 'accelerating_or_zero'] += 1
                                interval['hard_braking'] += int(action <= -2.5)
                            interval.update(actions=len(raw), prior_sum=p * len(raw),
                                            prevalence_sum=collector.prevalence * len(raw))
                        else:
                            scores = {key: weight * max(0., prior_probability(value, p) - p) for key, value in raw.items()}
                score_mean = float(np.mean(list(scores.values()))) if scores and collector is not None else None
                costs = begin_credit(env, actions)
                next_state, rewards, dones, _, _, replay_next = env.step(actions, scores)

                components = reward_components(env, rewards)
                if v3:
                    interval['efficiency_cost'] -= sum(part['efficiency'] for part in components.values())

                def commit(values, parts, states=state, commands=normalized, following=replay_next,
                           terminal=dones, index=steps + 1, number=episode + 1):
                    reward_log.record(values, index, number, parts)
                    for vehicle, value in values.items():
                        agent.replay_buffer.add(states[vehicle], np.asarray(commands[vehicle]), value,
                                                following[vehicle], bool(terminal.get(vehicle, False)))

                dispatch(env, costs, rewards, components, commit)
                for vehicle, done in dones.items():
                    if done:
                        next_state.pop(vehicle, None)
                state = next_state
                steps += 1
                if (steps % hp['update_every'] == 0 and agent.replay_buffer.size >= 256
                        and steps >= hp.get('learning_starts', 0)):
                    losses = agent.train()
                    sac_updates += losses['updates']
                    risk_loss = None
                    risk_diagnostics = None
                    risk_status = collector.sampling_status(128) if optimized and collector is not None else None
                    if variant != 's0':
                        for _ in range(hp['risk_updates_per_trigger']):
                            risk_attempts += 1
                            s, a, mask, y = collector.sample(128)
                            if s is not None:
                                if optimized:
                                    calibration = {}
                                    if credit is not None:
                                        calibration = dict(natural=collector.sample_natural(128),
                                                           prior=collector.smoothed_prior,
                                                           calibration_weight=hp['calibration_weight'])
                                    risk_diagnostics = isolated_balanced_update(
                                        predictor, (s, a, mask, y), device,
                                        seed=seed + 1000003 + risk_updates, **calibration)
                                    risk_loss = risk_diagnostics['loss']
                                elif modern:
                                    risk_loss = prior_weighted_update(
                                        predictor, (s, a, mask, y), collector.prevalence, device,
                                        hp.get('risk_positive_prior_floor', 0.0))
                                else:
                                    balanced_update(predictor, (s, a, mask, y), device)
                                risk_updates += 1
                                if risk_loss is not None:
                                    epoch_risk_losses.append(risk_loss)
                    if telemetry is not None:
                        row = dict(decision_steps=steps, epoch=episode + 1,
                            epoch_fraction=steps / hp['episode_decisions'], sac_updates=sac_updates,
                            risk_updates=risk_updates, risk_prevalence=collector.prevalence if collector is not None else None,
                            risk_weight=risk_weight(risk_updates, hp['risk_minimum_updates'], hp['risk_ramp_updates']),
                            risk_loss=risk_loss, losses=losses)
                        if optimized and collector is not None:
                            row.update(risk_training_mode=protocol.get('risk_training_mode', RISK_MODE),
                                risk_update_status=risk_status,
                                risk_batch_diagnostics=risk_diagnostics,
                                risk_reward_input_mean=score_mean,
                                reward_risk_weight=weight if collector is not None else None,
                                reward_risk_model_updates=reward_risk_updates if collector is not None else None)
                        if joint and collector is not None:
                            row['risk_prequential'] = collector.diagnostics()
                            if v3:
                                row['v3_interval_sums'] = dict(interval)
                                if risk_diagnostics:
                                    row['balanced_bce'] = risk_diagnostics['loss']
                                    row['natural_bce'] = risk_diagnostics.get('natural_bce')
                                    row['risk_objective'] = risk_diagnostics.get('objective', risk_diagnostics['loss'])
                                row['risk_efficiency_ratio'] = (
                                    interval['risk_cost_v3_actual'] / interval['efficiency_cost']
                                    if interval['efficiency_cost'] else None)
                                interval.clear()
                        telemetry.write(json.dumps(row) + '\n')
                        telemetry.flush()
                        if writer is not None:
                            log_training(writer, row)
                            writer.flush()
                progress.update(steps, episode=episode + 1, simulation_step=env.env_step,
                                sac_updates=sac_updates, risk_updates=risk_updates,
                                replay_size=agent.replay_buffer.size)
            if credit is not None:
                credit.flush(env.env_step, final=True)
            reward_summary = reward_log.episode_summary(reward_start, episode + 1, steps)
            if v3:
                reward_summary['risk_diagnostics'] = collector.epoch_summary()
            if credit is not None:
                reward_summary.update(training_reward=protocol['training_reward'],
                                      traffic=scene['train_schedule'][episode]['scenario_id'],
                                      simulation_seed=env.sumo_interface.seed)
            write_json(output / ('reward-episode-{:04d}.json'.format(episode)), reward_summary)
            if writer is not None:
                from tensorboard_live import log_reward
                log_reward(writer, reward_summary)
                writer.flush()
            if observer is not None:
                metrics = observer.metrics.summary()
                write_json(output / ('metrics-episode-{:04d}.json'.format(episode)), metrics)
                progress.stage('episode_complete', 'Episode physical metrics saved', last_episode_metrics=metrics)
                print('[metrics] AQL={} AWT={} CR(%)={} speed={} arrived={} collision_events_per_1000_departed={}'.format(
                    metrics['aql'], metrics['awt'], metrics.get('reference_cr_percent'), metrics['mean_speed'], metrics['arrived'],
                    metrics['collision_events_per_1000_departed']), flush=True)
                if writer is not None:
                    log_episode(writer, dict(metrics,
                        risk_loss_mean=float(np.mean(epoch_risk_losses)) if epoch_risk_losses else None,
                        risk_loss_count=len(epoch_risk_losses)), episode + 1)
                    writer.flush()
                observer.close()
                observer = None
            episode += 1
        progress.stage('saving', 'Saving final checkpoints; training is not marked completed yet')
        torch.save(agent.actor.state_dict(), str(output / 'actor.pth'))
        torch.save(agent.q_critic.state_dict(), str(output / 'critic.pth'))
        if not (original and variant == 's0'):
            torch.save(predictor.state_dict(), str(output / 'risk.pth'))
        completed = True
    finally:
        with ExitStack() as cleanup:
            for resource in (getattr(agent, 'replay_buffer', None), writer, telemetry, observer, reward_log):
                if resource is not None and hasattr(resource, 'close'):
                    cleanup.callback(resource.close)
            if collector is not None:
                cleanup.callback(collector.close, 'collection_end' if completed else 'collection_interrupted')
            if env is not None:
                cleanup.callback(env.close)
    report = dict(completed=completed, variant=variant, seed=seed, decision_steps=steps,
                  rewards=reward_log.summary(),
                  sac_updates=sac_updates, risk_updates=risk_updates, risk_update_attempts=risk_attempts,
                  safe_pool=len(collector.active_buffer) if collector is not None else 0,
                  collision_pool=len(collector.risk_active_buffer) if collector is not None else 0,
                  initial_actor_sha256=sha_file(actor_initial),
                  actor_sha256=sha_file(output / 'actor.pth'),
                  risk_sha256=sha_file(output / 'risk.pth') if not (original and variant == 's0') else None,
                  risk_supervision='p4-h10-v1' if collector is not None else None,
                  inference=runtime.summary() if runtime is not None else {'calls': 0},
                  risk_parameter_count=sum(p.numel() for p in predictor.parameters()),
                  policy_parameter_count=sum(p.numel() for p in agent.actor.parameters()),
                  critic_parameter_count=sum(p.numel() for p in agent.q_critic.parameters()),
                  training_seconds=time.monotonic() - started,
                  network_config=predictor.network_config, initialized_from_scratch=True)
    if modern:
        report.update(protocol_version=protocol['version'], reward_version=protocol.get('reward_version', 'physical-progress-v3'),
                      final_risk_weight=risk_weight(risk_updates, hp['risk_minimum_updates'], hp['risk_ramp_updates']),
                      natural_window_size=len(collector.natural_window) if collector is not None else 0,
                      natural_prevalence=collector.prevalence if collector is not None else None,
                      risk_score_mean=(risk_score_sum / risk_score_count if risk_score_count else None),
                      risk_score_fraction_above_half=(risk_score_high / risk_score_count if risk_score_count else None),
                      risk_positive_prior_floor=hp.get('risk_positive_prior_floor', 0.0),
                      online_hyperparameters=hp)
        if optimized and collector is not None:
            report.pop('risk_positive_prior_floor', None)
            report.update(risk_training_mode=RISK_MODE,
                risk_score_interpretation='50:50 discriminative score, not a natural collision probability',
                risk_reward_mapping='gate * max(0, 2*score-1); common coefficient -3 in Env',
                risk_sampling=collector.sampling_status(128) if collector is not None else None,
                risk_random_stream='private Python sampler; isolated per-update torch seed')
        report['storage_configuration'] = storage
        if joint and collector is not None:
            report.update(risk_reward_mapping='gate * max(0, prior_corrected_score - smoothed_prior); coefficient -3',
                          risk_score_interpretation='balanced score; prior correction assumes stable class-conditionals',
                          risk_prequential=collector.diagnostics())
        if credit is not None:
            report['training_reward'] = protocol['training_reward']
            report['collision_credit'] = dict(credit.stats)
            if collector is not None:
                report['risk_training_mode'] = 'balanced-plus-natural-v2'
        if v3:
            report.update(risk_v3=v3, risk_reward_mapping='bounded-excess-v3; coefficient -3')
        report['effective_journal_storage'] = dict(risk='xz' if compression and collector is not None else None, rewards='gzip')
        if tensorboard_dir is not None:
            report['tensorboard_logdir'] = str(tensorboard_dir.resolve())
    if protocol.get('metric_schema'):
        from experiment_plan import protocol_hash
        report.update(metric_schema=protocol['metric_schema'],
                      implementation_revision=protocol['implementation_revision'],
                      protocol_sha256=protocol_hash(protocol))
    if protocol.get('profile') == ABLATION_PROFILE:
        report.update(experiment_name=protocol['experiment_name'],
                      predictor_architecture=protocol['predictor_architecture'])
    write_json(output / 'result.json', report)


def evaluate(protocol, scene, variant, seed, model_dir, output, device):
    seed_all(seed)
    actor_path, risk_path = model_dir / 'actor.pth', model_dir / 'risk.pth'
    trained = json.loads((model_dir / 'result.json').read_text(encoding='utf-8'))
    if not trained.get('completed') or trained.get('variant') != variant:
        raise ValueError('Evaluation requires completed training for the selected variant')
    if protocol.get('version') == 'original-v1' and trained.get('protocol_version') != 'original-v1':
        raise ValueError('Historical weights cannot be evaluated as an original-v1 experiment')
    if (protocol.get('version') == 'original-v1'
            and trained.get('online_hyperparameters') != protocol.get('online')):
        raise ValueError('Frozen evaluation requires the exact training hyperparameters')
    if protocol.get('version') == 'original-v1' and (
            trained.get('decision_steps') != protocol['online']['decision_steps'] or not trained.get('sac_updates')):
        raise ValueError('Frozen evaluation requires the full original training budget and real SAC updates')
    if protocol.get('metric_schema'):
        from experiment_plan import protocol_hash
        if trained.get('protocol_sha256') != protocol_hash(protocol):
            raise ValueError('Historical or different protocol cannot enter the current metric/reward revision')
    checkpoints = [(actor_path, 'actor_sha256')]
    if not (protocol.get('version') == 'original-v1' and variant == 's0'):
        checkpoints.append((risk_path, 'risk_sha256'))
    for path, key in checkpoints:
        if sha_file(path) != trained[key]:
            raise ValueError('Frozen model changed after training: ' + path.name)
    actor = Actor(98, 1, (256, 256)).to(device).eval()
    actor.load_state_dict(torch.load(str(actor_path), map_location=device))
    predictor = worker_predictor(variant, protocol).to(device).eval()
    if protocol.get('profile') == ABLATION_PROFILE and (
            trained.get('seed') != seed or trained.get('network_config') != predictor.network_config):
        raise ValueError('Ablation seed or network differs from the training checkpoint')
    if (risk_path, 'risk_sha256') in checkpoints:
        predictor.load_state_dict(torch.load(str(risk_path), map_location=device))
    # The reference test_sac.py disables the safety predictor and evaluates the
    # frozen deterministic actor only.  Risk is a training-time reward shaper,
    # not an evaluation-time controller.
    runtime = None if protocol.get('version') == 'original-v1' else OnlineRiskRuntime(predictor, device)
    compression = protocol.get('storage', {}).get('journal_compression', 'gzip') if protocol.get('version') in ('main-v3', 'original-v1') else None
    observer = PhysicalObserver(output / 'physical.jsonl', compression=compression)
    env = None
    reward_log = None
    horizon = scene.get('evaluation_steps', protocol['evaluation']['simulation_steps'])
    try:
        reward_log = RewardRecorder(output / 'rewards.jsonl', compression='gzip')
        config = env_config(scene, seed, predictor, observer=observer, horizon=horizon)
        if protocol.get('version') == 'original-v1':
            config['use_safety_predictor'] = False
        if protocol.get('version') in ('main-v3', 'original-v1'):
            config['reward_version'] = protocol.get('reward_version', 'physical-progress-v3')
        env = Env(config)
        state, _ = env.reset()
        if env.env_step > horizon:
            raise ValueError('Reset exceeded fixed evaluation horizon')
        while env.env_step < horizon:
            if not state:
                state, _, _, _, _, _ = env.step()
                continue
            with torch.no_grad():
                tensor = torch.as_tensor(np.asarray(list(state.values())), dtype=torch.float32, device=device)
                actions, _ = actor(tensor, deterministic=True, with_logprob=False)
            actions = dict(zip(state, actions.cpu().numpy().reshape(-1) * env.max_acc))
            scores = runtime.score(env, state, actions) if runtime is not None else {key: 0.0 for key in state}
            state, rewards, dones, _, _, _ = env.step(actions, scores)
            reward_log.record(rewards, reward_log.decisions + 1, 1, reward_components(env, rewards))
            for vehicle, done in dones.items():
                if done:
                    state.pop(vehicle, None)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            try:
                observer.close()
            finally:
                if reward_log is not None:
                    reward_log.close()
    metrics = audit_physical(output / 'physical.jsonl')
    if metrics != observer.metrics.summary() or metrics['simulation_steps'] != horizon:
        raise ValueError('Physical audit/horizon mismatch')
    for path, key in checkpoints:
        if sha_file(path) != trained[key]:
            raise ValueError('Frozen model changed during evaluation: ' + path.name)
    report = dict(completed=True, variant=variant, evaluation_seed=seed, density=scene['density'],
                  scenario_id=scene['scenario_id'], actor_sha256=sha_file(actor_path),
                  risk_sha256=sha_file(risk_path) if (risk_path, 'risk_sha256') in checkpoints else None,
                  sac_updates=0, risk_updates=0,
                  metrics=metrics, rewards=reward_log.summary(),
                  protocol_version=protocol.get('version'),
                  inference=runtime.summary() if runtime is not None else {'calls': 0},
                  physical_sha256=journal_digest_size(output / 'physical.jsonl')[0],
                  physical_file=journal_path(output / 'physical.jsonl').name,
                  physical_storage_sha256=sha_file(journal_path(output / 'physical.jsonl')))
    if protocol.get('metric_schema'):
        from experiment_plan import protocol_hash
        report.update(metric_schema=protocol['metric_schema'],
                      implementation_revision=protocol['implementation_revision'],
                      protocol_sha256=protocol_hash(protocol))
    if protocol.get('profile') == ABLATION_PROFILE:
        report.update(experiment_name=protocol['experiment_name'],
                      predictor_architecture=protocol['predictor_architecture'])
    write_json(output / 'result.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'offline', 'evaluate'))
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--density', default='nominal')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tensorboard-root', type=Path,
                        default=ROOT / 'tensorboard_logs/unsignalizedIntersections')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    protocol = plan['protocol']
    if protocol.get('version') == 'original-v1':
        from experiment_plan import verify_plan
        verify_plan(plan)
    if protocol.get('version') in ('main-v3', 'original-v1'):
        if args.mode == 'offline':
            raise ValueError('The current protocol is online from scratch; offline fitting is outside its scope')
        for relative, expected in plan.get('source_sha256', {}).items():
            if sha_file(ROOT / relative) != expected:
                raise ValueError('Source changed after plan preparation: ' + relative)
        for name, expected in plan.get('input_sha256', {}).items():
            if sha_file(ROOT / 'src/sac_rwb/real_data' / name) != expected:
                raise ValueError('Scene source changed after plan preparation: ' + name)
    if protocol.get('version') == 'original-v1':
        from algos.experiment_scope import validate_protocol, ALL_VARIANTS
        validate_protocol(protocol)
        if args.variant not in protocol['experiments']:
            raise ValueError('Experiment is outside the original design: ' + args.variant)
        if args.density != 'nominal':
            raise ValueError('Only the common nominal test flow is in the original scope')
        if args.mode == 'evaluate' and args.variant != 'fcfs' and args.model_dir is None:
            raise ValueError('Frozen policy evaluation requires --model-dir')
        if args.variant in ('ppo', 'fcfs', 'mixed'):
            from original_worker import run_system
            result = run_system(args, plan)
            if args.mode == 'evaluate' and protocol.get('metric_schema'):
                from export_test_curves import export
                export(args.output, args.output / 'test-curves.csv')
            return result
    if args.mode == 'offline':
        if corpus_fingerprint(plan['common_corpus']) != plan['common_corpus_sha256']:
            raise ValueError('Common corpus changed after protocol preparation')
        corpus = load_corpus(plan['common_corpus'])
        result = fit_offline(args.variant, args.seed, corpus, protocol['offline']['updates'],
                             protocol['offline']['batch_size'], args.device, args.output,
                             corpus_id=plan['common_corpus_sha256'])
        if corpus_fingerprint(plan['common_corpus']) != plan['common_corpus_sha256']:
            raise ValueError('Common corpus changed during fitting')
        return
    make_directory(args.output, new=True)
    if protocol.get('profile') == ABLATION_PROFILE:
        # SUMO writes a relative "sumolog". All planned paths are absolute.
        os.chdir(str(args.output))
    if args.mode == 'train':
        train(protocol, plan['scenarios']['train'], args.variant, args.seed, args.output, args.device,
              tensorboard_root=args.tensorboard_root)
    else:
        evaluate(protocol, plan['scenarios']['test-' + args.density], args.variant, args.seed,
                 args.model_dir, args.output, args.device)
        if protocol.get('metric_schema'):
            from export_test_curves import export
            export(args.output, args.output / 'test-curves.csv')


if __name__ == '__main__':
    main()
