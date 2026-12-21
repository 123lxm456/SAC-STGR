"""Assign one cost per vehicle collision onset to recent actions in physical time."""
from collections import Counter, deque
from math import exp


class CollisionCredit:
    def __init__(self, horizon=10, decay=.2, penalty=10.):
        if horizon < 1 or decay < 0 or penalty < 0:
            raise ValueError('Invalid collision horizon, decay or penalty')
        self.horizon, self.decay, self.penalty = horizon, decay, penalty
        self.queue = deque()
        self.pending = {}
        self.active = set()
        self.stats = Counter()

    def stage(self, step, vehicles):
        # Keep step batches in decision order for PPO GAE and reward journals.
        costs = dict.fromkeys(vehicles, 0.)
        for key, real in vehicles.items():
            self.pending.setdefault(real, []).append((step, costs, key))
        return costs

    def observe(self, step, collided, arrived, present):
        collided = set(collided)
        for real in list(self.pending):
            rows = self.pending[real]
            if real in collided:
                if real not in self.active:
                    weights = [exp(-self.decay * (step - t - 1)) for t, _, _ in rows]
                    total = sum(weights)
                    for (_, costs, key), weight in zip(rows, weights):
                        costs[key] = -self.penalty * weight / total
                    self.stats['credited_vehicle_events'] += 1
                del self.pending[real]
            elif real in arrived or real not in present:
                if real not in arrived:
                    self.stats['censored_missing'] += len(rows)
                del self.pending[real]
            else:
                keep = [row for row in rows if step - row[0] < self.horizon]
                if keep:
                    self.pending[real] = keep
                else:
                    del self.pending[real]
        self.active = collided

    def enqueue(self, step, costs, components, commit):
        self.queue.append((step, costs, components, commit))
        self.flush(step + 1)

    def flush(self, now, final=False):
        while self.queue and (final or now - self.queue[0][0] >= self.horizon):
            _, costs, components, commit = self.queue.popleft()
            adjusted = {}
            for key, row in components.items():
                # Replace the immediate charge, never stack both penalties.
                total = row['efficiency'] + row['risk'] + costs[key]
                adjusted[key] = dict(row, collision=costs[key], total=total)
            commit({key: row['total'] for key, row in adjusted.items()}, adjusted)
        if final:
            self.stats['censored_boundary'] += sum(map(len, self.pending.values()))
            self.pending.clear()
            self.active.clear()


def training_epoch(env, scene, epoch, seed):
    variants = scene.get('train_schedule')
    if variants:
        # Same demand files and simulator RNG for every policy, including resume.
        variant = variants[epoch]
        interface = env.sumo_interface
        interface.cfg = env.cfg = env.config['cfg'] = variant['config']
        interface.seed = seed + 1009 * epoch
        interface.sumo_cmd = interface.generate_sumo()


def begin_credit(env, keys):
    credit = getattr(env, 'config', {}).get('collision_credit')
    if credit is not None:
        return credit.stage(env.env_step, {k: env.convert_virtual_id_to_real_id(k) for k in keys})


def dispatch(env, costs, rewards, components, commit):
    credit = getattr(env, 'config', {}).get('collision_credit')
    if credit is None:
        commit(rewards, components)
    else:
        if set(costs) != set(components):
            raise ValueError('Delayed credit requires one reward per commanded vehicle')
        credit.enqueue(env.env_step - 1, costs, components, commit)
