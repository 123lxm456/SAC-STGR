"""Shared v3 base reward, independent of the choice of risk architecture."""

def physical_reward(progress, collided, risk, reference_speed=10.0):
    # One second of travel at reference speed offsets one second of time cost.
    # No action-sign reward: braking cannot earn a collision bonus.
    efficiency = min(1.0, max(0.0, progress) / reference_speed) - 1.0
    return efficiency - 3.0 * risk - 10.0 * float(collided)
