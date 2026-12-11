"""Only the three system references required by the original experiment design.

PPO is a shared continuous policy. FCFS uses the SUMO network's actual request
foes. Wang et al.'s Rainbow DQN is deliberately an explicit author adapter:
there is no substitute rule or discrete PPO silently called the published method.
"""

import hashlib
import importlib.util
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PPO_NUMERICS_VERSION = 'latent-kl-v4'


class PPONumericalError(ValueError):
    """A failed PPO minibatch; optimizer.step has not run for this minibatch."""


class _PPOKLStop(Exception):
    def __init__(self, kl):
        self.kl = kl


class PPOAgent:
    """Tanh-Gaussian PPO with per-vehicle GAE and a shared actor/critic.

    Call record before update, while the rollout policy is unchanged. A distinct
    trajectory_id is required for every vehicle/control segment and episode.
    Rollout ends bootstrap from next_state unless that transition is terminal.
    """

    def __init__(self, state_dim=98, discrete=False, device='cpu', learning_rate=3e-4,
                 gamma=.99, gae_lambda=.95, clip_ratio=.2, epochs=10,
                 batch_size=256, entropy_coefficient=0.0, value_coefficient=.5,
                 max_grad_norm=.5, target_kl=None):
        if discrete:
            raise ValueError('The required PPO reference is continuous; mixed uses author Rainbow DQN')
        if state_dim <= 0 or batch_size <= 0 or epochs <= 0:
            raise ValueError('Positive PPO dimensions and optimization budget required')
        if not 0 < gamma <= 1 or not 0 <= gae_lambda <= 1 or not 0 < clip_ratio < 1:
            raise ValueError('Invalid PPO discount, GAE or clipping parameter')
        if target_kl is not None and (not math.isfinite(target_kl) or target_kl <= 0):
            raise ValueError('PPO target_kl must be positive and finite')
        self.device = torch.device(device)
        self.state_dim = state_dim
        self.actor = nn.Sequential(nn.Linear(state_dim, 256), nn.Tanh(),
                                   nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1)).to(self.device)
        self.critic = nn.Sequential(nn.Linear(state_dim, 256), nn.Tanh(),
                                    nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1)).to(self.device)
        self.log_std = nn.Parameter(torch.zeros(1, device=self.device))
        self.parameters = list(self.actor.parameters()) + list(self.critic.parameters()) + [self.log_std]
        self.named_parameters = ([('actor.' + key, value) for key, value in self.actor.named_parameters()]
                                 + [('critic.' + key, value) for key, value in self.critic.named_parameters()]
                                 + [('log_std', self.log_std)])
        self.optimizer = torch.optim.Adam(self.parameters, lr=learning_rate)
        self.gamma, self.gae_lambda, self.clip_ratio = gamma, gae_lambda, clip_ratio
        self.epochs, self.batch_size = epochs, batch_size
        self.entropy_coefficient, self.value_coefficient = entropy_coefficient, value_coefficient
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.rollout = []
        self.failure_context = self.failure_batch = None
        self.network_config = dict(algorithm='PPO', state_dim=state_dim, action_dim=1,
                                   numerics_version=PPO_NUMERICS_VERSION,
                                   hidden_sizes=[256, 256], distribution='tanh Gaussian',
                                   risk_predictor=False, learning_rate=learning_rate,
                                   gamma=gamma, gae_lambda=gae_lambda, clip_ratio=clip_ratio,
                                   epochs=epochs, batch_size=batch_size,
                                   entropy_coefficient=entropy_coefficient,
                                   value_coefficient=value_coefficient, max_grad_norm=max_grad_norm,
                                   target_kl=target_kl)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters)

    def _states(self, states):
        value = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        if value.ndim != 2 or value.shape[1] != self.state_dim or not bool(torch.isfinite(value).all()):
            raise ValueError('PPO states must be finite [N,state_dim]')
        return value

    def _distribution(self, states):
        mean = self.actor(states).squeeze(-1)
        return torch.distributions.Normal(mean, self.log_std.clamp(-5, 2).exp().expand_as(mean))

    @staticmethod
    def _log_prob(distribution, action):
        # Stored actions are float32 and may round to exactly +/-1 after tanh.
        action = action.clamp(-1 + 1e-6, 1 - 1e-6)
        latent = .5 * (torch.log1p(action) - torch.log1p(-action))
        return distribution.log_prob(latent) - torch.log(1 - action.square() + 1e-6)

    @staticmethod
    def _latent_log_prob(distribution, latent):
        # Stable log(1 - tanh(z)^2), including float32 actions rounded to +/-1.
        log_jacobian = 2 * (math.log(2.) - latent - F.softplus(-2 * latent))
        return distribution.log_prob(latent) - log_jacobian

    def sample_actions(self, states, deterministic=False):
        """Retain the actual Gaussian sample; inverse tanh loses saturated samples."""
        with torch.no_grad():
            distribution = self._distribution(self._states(states))
            latent = distribution.mean if deterministic else distribution.sample()
            return latent.tanh().cpu().numpy(), dict(
                latent_action=latent.cpu().numpy(),
                log_prob=self._latent_log_prob(distribution, latent).cpu().numpy(),
                mean=distribution.loc.cpu().numpy(), std=distribution.scale.cpu().numpy())

    def select_action(self, states, deterministic=False):
        return self.sample_actions(states, deterministic)[0]

    def record(self, state, action, reward, next_state, done, trajectory_id, policy_info=None):
        if trajectory_id is None:
            raise ValueError('PPO trajectory_id must identify vehicle, segment and episode')
        hash(trajectory_id)
        if not math.isfinite(float(action)) or abs(float(action)) > 1 or not math.isfinite(float(reward)):
            raise ValueError('Invalid PPO action or reward')
        with torch.no_grad():
            states, following = self._states([state]), self._states([next_state])
            sampled = torch.tensor([float(action)], dtype=torch.float32, device=self.device)
            if policy_info is None:
                # Compatibility for callers providing an unsaturated manual action.
                # Production training always supplies the original sampling metadata.
                if abs(float(action)) >= 1 - 1e-6:
                    raise ValueError('Saturated PPO action requires original policy_info')
                distribution = self._distribution(states)
                latent = .5 * (torch.log1p(sampled) - torch.log1p(-sampled))
                policy_info = dict(latent_action=float(latent[0]),
                                   log_prob=float(self._latent_log_prob(distribution, latent)[0]),
                                   mean=float(distribution.loc[0]), std=float(distribution.scale[0]))
            info = {key: float(policy_info[key]) for key in ('latent_action', 'log_prob', 'mean', 'std')}
            if (not all(math.isfinite(v) for v in info.values()) or info['std'] <= 0
                    or abs(math.tanh(info['latent_action']) - float(action)) > 2e-6):
                raise ValueError('Invalid or mismatched PPO sampling metadata')
            self.rollout.append(dict(state=np.asarray(state, np.float32).copy(), action=float(action),
                                     reward=float(reward), done=bool(done), trajectory_id=trajectory_id,
                                     log_prob=info['log_prob'], latent_action=info['latent_action'],
                                     old_mean=info['mean'], old_std=info['std'],
                                     value=float(self.critic(states)[0, 0]),
                                     next_value=float(self.critic(following)[0, 0])))

    def _advantages(self):
        advantages = np.empty(len(self.rollout), np.float32)
        following = {}
        for index in range(len(self.rollout) - 1, -1, -1):
            row = self.rollout[index]
            live = 0.0 if row['done'] else 1.0
            residual = row['reward'] + self.gamma * live * row['next_value'] - row['value']
            advantage = residual + self.gamma * self.gae_lambda * live * following.get(row['trajectory_id'], 0.0)
            advantages[index] = advantage
            following[row['trajectory_id']] = advantage
        returns = advantages + np.asarray([r['value'] for r in self.rollout], np.float32)
        return advantages, returns

    def _policy_loss(self, log_prob, old_log_prob, advantages):
        """Exact clipped PPO surrogate without exponentiating clipped-away tails.

        Clipping the ratio *after* exp can give finite loss but NaN gradients:
        exp(100) overflows in float32 and backward evaluates zero times infinity.
        For positive advantages only the upper tail is clipped; for negative
        advantages only the lower tail is clipped. Preserve the unbounded adverse
        tail and the existing nonfinite checks rather than silently skipping it.
        """
        log_ratio = log_prob - old_log_prob
        selected = torch.where(advantages > 0,
                               log_ratio.clamp(max=math.log1p(self.clip_ratio)),
                               log_ratio.clamp(min=math.log1p(-self.clip_ratio)))
        selected = torch.where(advantages == 0, torch.zeros_like(selected), selected)
        return -(selected.exp() * advantages).mean()

    def _clip_gradients(self):
        # Float32 sum-of-squares can overflow even when every gradient is finite.
        # Accumulate the norm in float64, then apply the same clipping coefficient.
        active = [(name, p) for name, p in self.named_parameters if p.grad is not None]
        if not active:
            return 0.0
        norms = torch.stack([torch.norm(p.grad.detach().double(), p=2) for _, p in active])
        finite = torch.isfinite(norms)
        if not bool(finite.all()):
            bad = [name for (name, _), ok in zip(active, finite.tolist()) if not ok]
            raise PPONumericalError('Nonfinite PPO gradient elements in ' + ', '.join(bad))
        total = torch.norm(norms, p=2)
        if not bool(torch.isfinite(total)):
            raise PPONumericalError('Nonfinite PPO float64 gradient norm')
        coefficient = (self.max_grad_norm / (total + 1e-6)).clamp(max=1.0)
        with torch.no_grad():
            for _, parameter in active:
                parameter.grad.mul_(coefficient.to(parameter.grad.dtype))
        return float(total)

    def _optimize_minibatch(self, states, actions, old_log_prob, advantages, returns,
                            latent_actions, old_means, old_stds):
        self.optimizer.zero_grad()
        distribution = self._distribution(states)
        log_prob = self._latent_log_prob(distribution, latent_actions)
        # KL is invariant under the same invertible tanh transform. Compute the
        # exact old-Normal || new-Normal KL, avoiding exp(log_ratio) estimates.
        with torch.no_grad():
            new_mean, new_std = distribution.loc.double(), distribution.scale.double()
            old_mean, old_std = old_means.double(), old_stds.double()
            kl = (torch.log(new_std / old_std)
                  + (old_std.square() + (old_mean - new_mean).square()) / (2 * new_std.square()) - .5).mean()
            if not bool(torch.isfinite(kl)):
                raise PPONumericalError('Nonfinite PPO analytic KL')
            if self.target_kl is not None and float(kl) > 1.5 * self.target_kl:
                raise _PPOKLStop(float(kl))
        policy_loss = self._policy_loss(log_prob, old_log_prob, advantages)
        value_loss = (self.critic(states).squeeze(-1) - returns).square().mean()
        # Retain the old RNG draw without connecting an inactive entropy term.
        entropy_latent = distribution.rsample()
        loss = policy_loss + self.value_coefficient * value_loss
        if self.entropy_coefficient:
            entropy = -self._latent_log_prob(distribution, entropy_latent).mean()
            loss = loss - self.entropy_coefficient * entropy
        if not bool(torch.isfinite(loss)):
            raise PPONumericalError('Nonfinite PPO optimization loss')
        loss.backward()
        norm = self._clip_gradients()
        self.optimizer.step()
        return float(policy_loss.detach()), float(value_loss.detach()), norm

    def failure_evidence(self):
        """One failing minibatch and pre-step policy, not a resumable training checkpoint."""
        gradients = {}
        summary = {}
        for name, parameter in self.named_parameters:
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach().cpu()
            gradients[name] = grad
            finite = torch.isfinite(grad)
            values = grad[finite]
            summary[name] = dict(nonfinite_elements=int((~finite).sum()),
                                 max_abs_finite=float(values.abs().max()) if values.numel() else None)
        context = dict(self.failure_context or {}, gradients=summary,
                       numerics_version=PPO_NUMERICS_VERSION)
        snapshot = dict(context=context, batch=self.failure_batch,
                        actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                        log_std=self.log_std.detach(), optimizer=self.optimizer.state_dict(),
                        gradients=gradients, network_config=self.network_config,
                        torch_rng_state=torch.get_rng_state(),
                        cuda_rng_state=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else [])
        return context, snapshot

    def update(self):
        if not self.rollout:
            return dict(updates=0, policy_loss=None, value_loss=None)
        advantages, returns = self._advantages()
        advantages = torch.as_tensor(advantages, device=self.device)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        returns = torch.as_tensor(returns, device=self.device)
        states = self._states([r['state'] for r in self.rollout])
        actions = torch.tensor([r['action'] for r in self.rollout], device=self.device)
        old_log_prob = torch.tensor([r['log_prob'] for r in self.rollout], device=self.device)
        latent_actions = torch.tensor([r['latent_action'] for r in self.rollout], device=self.device)
        old_means = torch.tensor([r['old_mean'] for r in self.rollout], device=self.device)
        old_stds = torch.tensor([r['old_std'] for r in self.rollout], device=self.device)
        updates = 0
        gradient_norm_max = 0.0
        kl_early_stop = False
        stopped_kl = None
        policy_value = value_value = None
        for epoch in range(self.epochs):
            order = torch.randperm(len(self.rollout), device=self.device)
            for start in range(0, len(order), self.batch_size):
                indices = order[start:start + self.batch_size]
                batch = dict(states=states[indices], actions=actions[indices],
                             old_log_prob=old_log_prob[indices], advantages=advantages[indices],
                             returns=returns[indices], latent_actions=latent_actions[indices],
                             old_means=old_means[indices], old_stds=old_stds[indices])
                try:
                    policy_value, value_value, norm = self._optimize_minibatch(**batch)
                except _PPOKLStop as stop:
                    kl_early_stop, stopped_kl = True, stop.kl
                    break
                except ValueError as error:
                    self.failure_context = dict(error=str(error), epoch=epoch + 1,
                        minibatch_start=start, minibatch_size=len(indices), completed_updates=updates)
                    self.failure_batch = {key: value.detach().cpu() for key, value in batch.items()}
                    raise PPONumericalError('{} (epoch={}, minibatch_start={})'.format(
                        error, epoch + 1, start)) from error
                gradient_norm_max = max(gradient_norm_max, norm)
                updates += 1
            if kl_early_stop:
                break
        self.rollout.clear()
        return dict(updates=updates, policy_loss=policy_value, value_loss=value_value,
                    gradient_norm_max=gradient_norm_max, kl_early_stop=kl_early_stop,
                    stopped_kl=stopped_kl)

    def save(self, path):
        torch.save(dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                        log_std=self.log_std.detach().cpu(), network_config=self.network_config), str(path))

    def load(self, path):
        value = torch.load(str(path), map_location=self.device)
        if value['network_config'] != self.network_config:
            raise ValueError('PPO checkpoint configuration differs from current policy')
        self.actor.load_state_dict(value['actor'])
        self.critic.load_state_dict(value['critic'])
        with torch.no_grad():
            self.log_std.copy_(value['log_std'].to(self.device))


class NetworkConflicts:
    """Connection-level foes from the supplied SUMO .net.xml, with no compass assumptions."""

    def __init__(self, network_path, junction_ids=None):
        root = ET.parse(str(network_path)).getroot()
        self.foes, self.internal, self.connections = {}, {}, {}
        self.route_connections = {}
        self._next_links_supported = None
        selected = None if junction_ids is None else set(junction_ids)
        junctions = {j.get('id'): j for j in root.findall('junction')
                     if selected is None or j.get('id') in selected}
        if selected is not None and set(junctions) != selected:
            raise ValueError('FCFS network is missing a controlled junction')
        for junction, element in junctions.items():
            for request in element.findall('request'):
                bits = request.get('foes', '')
                self.foes[(junction, int(request.get('index')))] = {
                    i for i, bit in enumerate(reversed(bits)) if bit == '1'}
        connections = root.findall('connection')
        # The request index is NOT a traffic-light signal linkIndex. In the
        # actual common network junction 334 has a different signal permutation.
        # Match sumolib.net.node.Node.getLinkIndex: ordered incoming lanes, then
        # each lane's outgoing connections in net-file order, skipping walking
        # area links except walkingarea -> crossing.
        edge_functions = {edge.get('id'): edge.get('function', '') for edge in root.findall('edge')}
        outgoing = {}
        for connection in connections:
            lane = connection.get('from', '') + '_' + connection.get('fromLane', '')
            outgoing.setdefault(lane, []).append(connection)
        request_indices = {}
        for junction, element in junctions.items():
            lanes = element.get('incLanes', '').split()
            if not lanes and element.findall('request'):
                raise ValueError('SUMO junction lacks ordered incoming lanes: ' + junction)
            index = 0
            for lane in lanes:
                for connection in outgoing.get(lane, []):
                    from_function = edge_functions.get(connection.get('from'), '')
                    to_function = edge_functions.get(connection.get('to'), '')
                    if to_function == 'walkingarea' or (from_function == 'walkingarea' and to_function != 'crossing'):
                        continue
                    request_indices[id(connection)] = (junction, index)
                    index += 1
        for conn in connections:
            source, via = conn.get('from', ''), conn.get('via', '')
            if source.startswith(':') or not via:
                continue
            junction = via[1:].rsplit('_', 2)[0]
            if junction not in junctions:
                continue
            resolved = request_indices.get(id(conn))
            if resolved is None or resolved[0] != junction:
                raise ValueError('Cannot resolve SUMO request index for ' + via)
            movement = (junction, resolved[1], conn.get('to'), int(conn.get('toLane')))
            if movement[:2] not in self.foes:
                raise ValueError('SUMO connection lacks a request foes row: ' + via)
            key = (source, int(conn.get('fromLane')), conn.get('to'))
            self.connections.setdefault(key, []).append(movement)
            self.route_connections.setdefault((source, conn.get('to')), set()).add(movement)
            self.internal.setdefault(via, set()).add(movement)
        # A movement can have a second internal lane after a yielding point.
        for _ in range(len(connections)):
            changed = False
            for conn in connections:
                source = conn.get('from', '') + '_' + conn.get('fromLane', '')
                via = conn.get('via')
                if source in self.internal and via:
                    old = len(self.internal.setdefault(via, set()))
                    self.internal[via].update(self.internal[source])
                    changed = changed or old != len(self.internal[via])
            if not changed:
                break

    def vehicle_movement(self, env, real_id):
        vehicle = env.vehicles[real_id]
        tc = env.sumo_interface.tc.vehicle
        route = list(tc.getRoute(real_id))
        index = tc.getRouteIndex(real_id)
        if index < 0 or index + 1 >= len(route):
            raise ValueError('FCFS cannot resolve upcoming movement for ' + real_id)
        options = self.connections.get((vehicle.road_id, int(vehicle.lane_index), route[index + 1]), [])
        if len(options) == 1:
            return options[0]
        # Lane-changing vehicles can still be on a lane which does not connect
        # to their next route edge. Multiple destination lanes are legal too.
        # Ask SUMO for its upcoming link (including its best-lane continuation),
        # rather than choosing the first XML connection or all possible turns.
        # getNextLinks also returns links beyond this junction: ONLY the first
        # link is eligible, and both its via and destination must match our net.
        get_links = getattr(tc, 'getNextLinks', None)
        links = ()
        if get_links is not None and self._next_links_supported is not False:
            from traci.exceptions import TraCIException
            try:
                links = get_links(real_id)
                self._next_links_supported = True
            except TraCIException as error:
                # Client API availability does not imply server support. Only
                # this specific unsupported-variable response is recoverable;
                # unknown vehicles and other TraCI failures must still stop.
                if 'unsupported variable 0x33 specified' not in str(error).lower():
                    raise
                self._next_links_supported = False
        candidates = self.route_connections.get((vehicle.road_id, route[index + 1]), set())
        if links:
            downstream, via = links[0][:2]
            resolved = [movement for movement in candidates
                        if movement in self.internal.get(via, ())
                        and downstream == movement[2] + '_' + str(movement[3])]
            if len(resolved) == 1:
                return resolved[0]
        else:
            # Older SUMO clients have getBestLanes but no getNextLinks. Use
            # their explicit best-lane offset and continuation, never a guessed
            # adjacent lane or a signal linkIndex (which is not a request ID).
            get_best = getattr(tc, 'getBestLanes', None)
            best = get_best(real_id) if get_best is not None else ()
            lane_id = vehicle.road_id + '_' + str(vehicle.lane_index)
            current = [entry for entry in best if entry[0] == lane_id]
            if len(current) == 1:
                target_index = int(vehicle.lane_index) + int(current[0][3])
                target_id = vehicle.road_id + '_' + str(target_index)
                for entry in best:
                    if entry[0] != target_id or not entry[4]:
                        continue
                    options = self.connections.get((vehicle.road_id, target_index, route[index + 1]), [])
                    resolved = [movement for movement in options
                                if movement[2] + '_' + str(movement[3]) in entry[5]]
                    if len(resolved) == 1:
                        return resolved[0]
        raise ValueError('FCFS cannot resolve SUMO upcoming link for {}: road={}, lane={}, '
                         'next_edge={}, lane_options={}, next_links={}'.format(
                             real_id, vehicle.road_id, vehicle.lane_index,
                             route[index + 1], options, links[:1]))

    def conflicts(self, first, second):
        if first[0] != second[0]:
            return False
        if first[1] == second[1]:
            return True  # Do not reserve the same entry twice in one decision.
        if first[2:] == second[2:]:
            return True  # Merging into the same downstream lane also conflicts.
        return (second[1] in self.foes[first[:2]] or first[1] in self.foes[second[:2]])

    def occupied_movements(self, env):
        tc = env.sumo_interface.tc.vehicle
        occupied = set()
        for real_id in tc.getIDList():
            lane = tc.getLaneID(real_id)
            if lane in self.internal:
                occupied.update(self.internal[lane])
            elif lane.startswith(':'):
                junction = lane[1:].rsplit('_', 2)[0]
                if any(key[0] == junction for key in self.foes):
                    raise ValueError('FCFS cannot resolve occupied internal lane ' + lane)
        return occupied


class FCFSController:
    """First entry into the control zone wins when network conflicts allow entry."""

    def __init__(self, network_path, junction_ids=('229', '499', '332', '334')):
        self.network = NetworkConflicts(network_path, junction_ids)
        self.reset()

    def reset(self):
        self.arrivals = {}

    def observe(self, env, sim_res=None):
        """Call after EVERY simulation step, including reset/idle steps.

        Arrival precedes queue-head eligibility: observing action-state keys alone
        would incorrectly timestamp a following vehicle only when its leader left.
        The runner's physical observer calls this hook after Env updates vehicles.
        """
        present = {}
        physical_ids = set(env.sumo_interface.tc.vehicle.getIDList())
        for real_id, vehicle in env.rl_vehicles.items():
            if real_id not in physical_ids or not env.need_to_control(vehicle):
                continue
            junction, _ = env.map.get_veh_moving_direction(vehicle)
            if not any(key[0] == junction for key in self.network.foes):
                continue
            previous = self.arrivals.get(real_id)
            present[real_id] = (env.env_step, junction) if previous is None or previous[1] != junction else previous
        self.arrivals = present

    def actions(self, env, states):
        self.observe(env)
        candidates = []
        for virtual_id in states:
            real_id = env.convert_virtual_id_to_real_id(virtual_id)
            movement = self.network.vehicle_movement(env, real_id)
            if real_id not in self.arrivals:
                raise ValueError('FCFS action vehicle is outside observed control zone: ' + real_id)
            candidates.append((self.arrivals[real_id][0], real_id, virtual_id, movement))
        reservations = list(self.network.occupied_movements(env))
        actions = {}
        for _, real_id, virtual_id, movement in sorted(candidates):
            vehicle = env.vehicles[real_id]
            distance = max(0.0, float(env.get_distance_to_intersection(vehicle)))
            stopping = -float(vehicle.speed) ** 2 / (2 * max(distance, 1e-3))
            allowed = not any(self.network.conflicts(movement, occupied) for occupied in reservations)
            actions[virtual_id] = float(env.max_acc if allowed else np.clip(stopping, env.min_acc, env.max_acc))
            if allowed:
                reservations.append(movement)
        return actions


MIXED_DOI = '10.1177/02783649241284069'


def require_mixed_adapter(spec=None, device='cpu'):
    """Load a reviewed author implementation adapter, or fail before a run starts.

    The adapter must expose train(protocol, scene, seed, output, device) and
    evaluate(protocol, scene, seed, model_dir, output, device). It owns author
    Rainbow DQN, 96-field observations, conflict reward/arbitration and checkpoint
    handling, and must use the shared PhysicalObserver/audit_physical contract
    for the five common metrics (the adapter API has no observer argument).
    A configured adapter is required: a manifest alone is not an implementation.
    """
    if not spec or spec.get('status') != 'configured':
        raise NotImplementedError('mixed requires a reviewed Wang et al. author Rainbow DQN adapter; '
                                  'status=requires_author_adapter, no substitute policy is run')
    expected = dict(doi=MIXED_DOI, algorithm='Rainbow DQN', observation_dim=96,
                    action_space='Stop/Go', reward='author conflict-aware reward',
                    conflict_resolution='author waiting-time/queue arbitration')
    if spec.get('implementation') == 'wang-author-code-v1':
        # The released Env.flexible is occupancy/max-wait based, unlike the
        # paper's prose. Do not claim an unimplemented queue-score arbiter.
        expected['conflict_resolution'] = 'author-code flexible occupancy/wait mechanism'
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError('mixed author adapter metadata mismatch: ' + key)
    if not spec.get('source_revision'):
        raise ValueError('mixed requires an immutable author source revision')
    path = Path(spec.get('adapter_path', '')).resolve()
    if not path.is_file() or path.suffix != '.py':
        raise ValueError('mixed adapter_path must name an existing Python implementation')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != spec.get('adapter_sha256'):
        raise ValueError('mixed adapter source hash mismatch')
    module_spec = importlib.util.spec_from_file_location('sac_stgr_author_mixed_adapter', str(path))
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    adapter = module.create_adapter(spec, device=device)
    if not all(callable(getattr(adapter, name, None)) for name in ('train', 'evaluate')):
        raise ValueError('mixed adapter must implement both author training and frozen evaluation')
    return adapter
