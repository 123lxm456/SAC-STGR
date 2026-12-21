"""Wrap the shared physical Env without changing its queues or collision fields."""
from algos.mixed_author.observation import AuthorSnapshot
from algos.mixed_author.controller import conflict, command
from algos.mixed_author.reward import author_reward


class MixedEnvironment:
    def __init__(self, env, execution='common', mechanism='flexible'):
        self.env, self.execution, self.mechanism = env, execution, mechanism
        self.contexts, self.states = {}, {}
        if execution == 'author':
            # Isolated reference track only. Shared Env clamps using these bounds.
            env.max_acc, env.min_acc = 100.0, -100.0

    def observations(self, raw):
        snapshot = AuthorSnapshot.capture(self.env)
        states, contexts = {}, {}
        for virtual_id in raw:
            if self.env.previous_dones.get(virtual_id, False):
                continue
            real_id = self.env.convert_virtual_id_to_real_id(virtual_id)
            if real_id not in self.env.rl_vehicles:
                continue
            vehicle = self.env.rl_vehicles[real_id]
            if not self.env.need_to_control(vehicle):
                continue
            junction, movement = self.env.map.get_veh_moving_direction(vehicle)
            contexts[virtual_id] = (junction, movement, real_id)
            states[virtual_id] = snapshot.encode(junction, movement)
        self.contexts, self.states = contexts, states
        return states

    def reset(self):
        raw, _ = self.env.reset()
        return self.observations(raw)

    def step(self, requested=None):
        requested = {} if requested is None else requested
        if set(requested) != set(self.states):
            raise ValueError('Every active author agent needs exactly one request')
        before, contexts = AuthorSnapshot.capture(self.env), dict(self.contexts)
        commands, controls = {}, {}
        for virtual_id, action in requested.items():
            junction, movement, real_id = contexts[virtual_id]
            vehicle = self.env.rl_vehicles[real_id]
            blocked = bool(action == 1 and conflict(before, junction, movement, self.mechanism))
            row = command(action, vehicle.speed, self.env.get_distance_to_intersection(vehicle), blocked, self.execution)
            commands[virtual_id] = row
            controls[virtual_id] = row['executed_acceleration']
        raw, physical_rewards, dones, _, _, _ = self.env.step(controls)
        after = AuthorSnapshot.capture(self.env)
        rewards, next_states, terminals = {}, {}, {}
        present = set(self.env.sumo_interface.tc.vehicle.getIDList())
        arrived = {vehicle.id for vehicle in self.env.new_arrived}
        for virtual_id, action in requested.items():
            junction, movement, real_id = contexts[virtual_id]
            reason = None
            if real_id in arrived:
                reason = 'arrived'
            elif real_id not in present:
                reason = 'removed'
            elif dones.get(virtual_id, False) and not self.env.rl_vehicles[real_id].road_id.startswith(':'):
                reason = 'uncontrolled_exit'
            next_states[virtual_id] = after.encode(junction, movement)
            rewards[virtual_id] = author_reward(action, after.waits[junction][movement],
                                               commands[virtual_id]['shield_override'], reason)
            terminals[virtual_id] = bool(dones.get(virtual_id, False) or reason)
            commands[virtual_id].update(junction=junction, movement=movement, real_id=real_id,
                                        author_reward=rewards[virtual_id],
                                        physical_reward=physical_rewards.get(virtual_id),
                                        terminal=terminals[virtual_id], terminal_reason=reason)
        states = self.observations(raw)
        return states, rewards, terminals, next_states, commands


def create_environment(scene, seed, observer=None, execution='common', mechanism='flexible'):
    # Lazy imports keep inspection, protocol preparation and unit tests SUMO-free.
    from Env import Env
    config = dict(metric_schema=scene.get('metric_schema'), junction_list=['229', '499', '332', '334'], spawn_rl_prob={},
                  probablity_RL=1.0, cfg=scene['config'], map_xml=scene['network'], render=False,
                  max_episode_steps=scene.get('evaluation_steps', 1000), max_reset_wait_steps=1000,
                  conflict_mechanism='flexible', sumo_seed=seed,
                  traffic_light_program={'disable_state': 'G', 'disable_light_start': 0},
                  use_safety_predictor=False, physical_observer=observer,
                  reward_version='physical-progress-v4')
    return MixedEnvironment(Env(config), execution, mechanism)
