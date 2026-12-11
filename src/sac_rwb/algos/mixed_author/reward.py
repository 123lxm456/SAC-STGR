"""Author reward, independent of physical-progress-v4 evaluation reward."""


def author_reward(action, next_mean_wait, blocked, terminal_reason=None):
    if action not in (0, 1):
        raise ValueError('Author reward requires requested Stop/Go action')
    if terminal_reason in ('arrived', 'uncontrolled_exit'):
        return 0.0
    if terminal_reason == 'removed':
        return -1.0
    waiting = min(200.0, max(0.0, float(next_mean_wait))) / 200.0
    return (waiting if action == 1 else -waiting) - float(action == 1 and blocked)
