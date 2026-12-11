"""Use the author's RLlib 2.5 DQN policy/loss/replay, not a replacement DQN.

Sampling is owned by our runner: one shared nonempty vehicle batch per decision.
One replay minibatch per collected decision after warmup is explicitly frozen;
there are no parallel SUMO workers or uncounted Algorithm.train() overshoots.
"""
import copy
import numpy as np


def effective_config(device='cpu', seed=11):
    import ray
    if ray.__version__ != '2.5.0':
        raise RuntimeError('Author adapter requires ray==2.5.0, found ' + ray.__version__)
    from ray.rllib.algorithms.dqn import DQNConfig
    config = (DQNConfig().framework('torch').resources(num_gpus=0 if device == 'cpu' else 1)
              .rollouts(num_rollout_workers=0)
              .training(num_atoms=51, noisy=False, hiddens=[512, 512, 512],
                        dueling=True, double_q=True, n_step=1, gamma=.99,
                        lr=5e-4, train_batch_size=32, v_min=-10.0, v_max=10.0,
                        num_steps_sampled_before_learning_starts=1000,
                        target_network_update_freq=500, tau=1.0, grad_clip=40.0,
                        adam_epsilon=1e-8,
                        model=dict(fcnet_hiddens=[256, 256], fcnet_activation='tanh'),
                        replay_buffer_config=dict(type='MultiAgentPrioritizedReplayBuffer',
                                                  capacity=50000, prioritized_replay_alpha=.5,
                                                  prioritized_replay_beta=.4, prioritized_replay_eps=1e-6))
              .exploration(exploration_config=dict(type='EpsilonGreedy', initial_epsilon=1.0,
                                                   final_epsilon=.02, epsilon_timesteps=10000)))
    result = config.to_dict()
    result.update(seed=seed, _enable_rl_module_api=False, _enable_learner_api=False)
    return result


class AuthorLearner:
    def __init__(self, device='cpu', seed=11):
        import gymnasium as gym
        import torch
        if device not in ('cpu', 'cuda') or (device == 'cuda' and not torch.cuda.is_available()):
            raise RuntimeError('Requested author policy device is unavailable: ' + device)
        from ray.rllib.algorithms.dqn import DQNTorchPolicy
        from ray.rllib.utils.replay_buffers.multi_agent_prioritized_replay_buffer import MultiAgentPrioritizedReplayBuffer
        self.config = effective_config(device, seed)
        self.policy = DQNTorchPolicy(gym.spaces.Box(-1, 1, shape=(96,), dtype=np.float32),
                                     gym.spaces.Discrete(2), self.config)
        if self.policy.device.type != device:
            raise RuntimeError('RLlib policy silently selected a different device')
        self.replay = MultiAgentPrioritizedReplayBuffer(capacity=50000, storage_unit='timesteps',
                                                        prioritized_replay_alpha=.5,
                                                        prioritized_replay_beta=.4,
                                                        prioritized_replay_eps=1e-6)
        self.updates = self.target_updates = self.decisions = self.agent_steps = 0

    def actions(self, states, explore):
        if not states:
            return {}
        values, _, _ = self.policy.compute_actions(np.stack(list(states.values())),
                                                   explore=explore, timestep=self.decisions)
        return dict(zip(states, (int(value) for value in values)))

    def record(self, states, actions, rewards, next_states, terminals, epoch_end=False):
        from ray.rllib.policy.sample_batch import SampleBatch, MultiAgentBatch
        keys = list(states)
        if not keys or any(set(value) != set(keys) for value in (actions, rewards, next_states, terminals)):
            raise ValueError('Every requested action needs a complete author transition')
        # All agents share a single policy. n_step=1; no cross-agent/epoch stitching.
        batch = SampleBatch({SampleBatch.OBS: np.stack([states[k] for k in keys]),
                             SampleBatch.NEXT_OBS: np.stack([next_states[k] for k in keys]),
                             SampleBatch.ACTIONS: np.asarray([actions[k] for k in keys], np.int64),
                             SampleBatch.REWARDS: np.asarray([rewards[k] for k in keys], np.float32),
                             SampleBatch.TERMINATEDS: np.asarray([terminals[k] for k in keys], bool),
                             SampleBatch.TRUNCATEDS: np.asarray([epoch_end and not terminals[k] for k in keys], bool)})
        self.replay.add(MultiAgentBatch({'shared_policy': batch}, 1))
        self.decisions += 1
        self.agent_steps += len(keys)
        self.policy.global_timestep = self.decisions

    def update(self):
        if self.decisions <= 1000:
            return None
        result = self.replay.sample(32).policy_batches['shared_policy']
        # TorchPolicy tensorizes SampleBatch in place, including its PER indices.
        indexes = np.asarray(result['batch_indexes']).copy()
        learned = self.policy.learn_on_batch(result)
        from ray.rllib.utils.numpy import convert_to_numpy
        errors = np.asarray(convert_to_numpy(learned['td_error']))
        self.replay.update_priorities({'shared_policy': (indexes, errors)})
        self.updates += 1
        if self.decisions % 500 == 0:
            self.policy.update_target(tau=1.0)
            self.target_updates += 1
        # RLlib 2.5 C51 leaves q_loss.stats empty: read the actual weighted
        # categorical loss, rather than mislabeling mean priority as DQN loss.
        loss = convert_to_numpy(self.policy.model_gpu_towers[0].tower_stats['q_loss'].loss.detach())
        return dict(policy_updates=self.updates, target_updates=self.target_updates,
                    dqn_loss=float(loss),
                    mean_abs_td_error=float(np.mean(np.abs(errors))))

    def state(self):
        return dict(policy=self.policy.get_state(), replay=self.replay.get_state(),
                    target_models=[{k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                                   for model in self.policy.target_models.values()],
                    decisions=self.decisions, agent_steps=self.agent_steps,
                    policy_updates=self.updates, target_updates=self.target_updates)

    def restore(self, state, training=True):
        self.policy.set_state(copy.deepcopy(state['policy']))
        targets = list(self.policy.target_models.values())
        if len(targets) != len(state['target_models']):
            raise ValueError('Checkpoint target-network topology changed')
        for model, weights in zip(targets, state['target_models']):
            model.load_state_dict(weights)
        if training:
            self.replay.set_state(copy.deepcopy(state['replay']))
        self.decisions, self.agent_steps = state['decisions'], state['agent_steps']
        self.updates, self.target_updates = state['policy_updates'], state['target_updates']

    def epsilon(self):
        return max(.02, 1.0 - .98 * min(self.decisions / 10000.0, 1.0))
