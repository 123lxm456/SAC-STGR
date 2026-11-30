"""Rewards actually returned by Env.step; no reconstruction from traffic metrics."""
import json
import math


class RewardRecorder:
    def __init__(self, path):
        self.stream = path.open('x', encoding='utf-8')
        self.total = 0.0
        self.transitions = 0
        self.decisions = 0

    def record(self, rewards, step, episode):
        values = [float(value) for value in rewards.values()]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Non-finite environment reward')
        total = math.fsum(values)
        self.total += total
        self.transitions += len(values)
        self.decisions += 1
        row = dict(decision_steps=step, episode=episode, reward_sum=total,
                   reward_count=len(values), reward_mean=total / len(values) if values else None)
        self.stream.write(json.dumps(row, allow_nan=False) + '\n')
        self.stream.flush()

    def summary(self):
        return dict(reward_sum=self.total, reward_count=self.transitions,
                    reward_mean=self.total / self.transitions if self.transitions else None,
                    reward_decisions=self.decisions)

    def close(self):
        self.stream.close()
