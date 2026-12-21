"""Record the reward consumed by the learner, including finalized v2 collision credit."""
import json
import math


def reward_components(env, rewards):
    """Read only the decomposition emitted for this exact environment step.

    Historical or synthetic environments without component telemetry return
    None; a missing measurement must never become an invented zero reward.
    """
    components = getattr(env, 'step_reward_components', None)
    if components is not None and set(components) != set(rewards):
        raise ValueError('Reward component IDs do not match returned rewards')
    return components


class RewardRecorder:
    def __init__(self, path, compression=None):
        if compression:
            from algos.journal_io import JournalWriter
            self.stream = JournalWriter(path, compression)
        else:
            self.stream = path.open('x', encoding='utf-8', newline='\n')
        self.total = 0.0
        self.transitions = 0
        self.decisions = 0
        self.component_totals = {}
        self.component_counts = {}

    def record(self, rewards, step, episode, components=None):
        values = [float(value) for value in rewards.values()]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Non-finite environment reward')
        total = math.fsum(values)
        component_values = {}
        if components is not None:
            if set(components) != set(rewards):
                raise ValueError('Reward component IDs do not match returned rewards')
            for vehicle, decomposition in components.items():
                if not all(key in decomposition for key in ('efficiency', 'risk', 'collision', 'total')):
                    raise ValueError('Incomplete environment reward decomposition')
                if not all(math.isfinite(float(value)) for value in decomposition.values()):
                    raise ValueError('Non-finite environment reward component')
                if not math.isclose(float(decomposition['total']), float(rewards[vehicle]),
                                    rel_tol=1e-6, abs_tol=1e-7):
                    raise ValueError('Component total differs from returned environment reward')
                if not math.isclose(math.fsum(float(decomposition[key]) for key in
                                              ('efficiency', 'risk', 'collision')),
                                    float(rewards[vehicle]), rel_tol=1e-6, abs_tol=1e-7):
                    raise ValueError('Reward components do not sum to total reward')
            for key in ('efficiency', 'risk', 'collision'):
                if components:
                    component_values[key] = [float(row[key]) for row in components.values()]
        self.total += total
        self.transitions += len(values)
        self.decisions += 1
        row = dict(decision_steps=step, episode=episode, reward_sum=total,
                   reward_count=len(values), reward_mean=total / len(values) if values else None)
        for key, measured in component_values.items():
            subtotal = math.fsum(measured)
            self.component_totals[key] = self.component_totals.get(key, 0.0) + subtotal
            self.component_counts[key] = self.component_counts.get(key, 0) + len(measured)
            row.update({key + '_reward_sum': subtotal,
                        key + '_reward_count': len(measured),
                        key + '_reward_mean': subtotal / len(measured)})
        self.stream.write(json.dumps(row, allow_nan=False) + '\n')
        self.stream.flush()

    def summary(self):
        result = dict(reward_sum=self.total, reward_count=self.transitions,
                      reward_mean=self.total / self.transitions if self.transitions else None,
                      reward_decisions=self.decisions)
        for key, total in self.component_totals.items():
            count = self.component_counts[key]
            result.update({key + '_reward_sum': total, key + '_reward_count': count,
                           key + '_reward_mean': total / count})
        return result

    def episode_summary(self, before, episode, decision_steps):
        """Subtract a pre-episode snapshot, preserving measured denominators."""
        after = self.summary()
        count = after['reward_count'] - before['reward_count']
        total = after['reward_sum'] - before['reward_sum']
        result = dict(episode=episode, decision_steps=decision_steps,
                      reward_sum=total, reward_count=count,
                      reward_mean=total / count if count else None,
                      reward_decisions=after['reward_decisions'] - before['reward_decisions'])
        for key in self.component_totals:
            prefix = key + '_reward_'
            measured_count = after[prefix + 'count'] - before.get(prefix + 'count', 0)
            if measured_count:
                measured_sum = after[prefix + 'sum'] - before.get(prefix + 'sum', 0.0)
                result.update({prefix + 'sum': measured_sum, prefix + 'count': measured_count,
                               prefix + 'mean': measured_sum / measured_count})
        return result

    def close(self):
        self.stream.close()
