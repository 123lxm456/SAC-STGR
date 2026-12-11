"""Source flexible mechanism, not the separate control_agent.py scheduler."""
import math

UNCONFLICT_SET = (('topstraight', 'topleft'), ('rightstraight', 'rightleft'),
                  ('bottomstraight', 'bottomleft'), ('leftstraight', 'leftleft'),
                  ('topstraight', 'bottomstraight'), ('leftstraight', 'rightstraight'),
                  ('topleft', 'bottomleft'), ('leftleft', 'rightleft'))


def conflict(snapshot, junction, movement, mechanism='flexible'):
    if mechanism not in ('flexible', 'standard', 'off'):
        raise ValueError('Unknown author conflict mechanism')
    if mechanism == 'off':
        return False
    allowed = {movement}
    for pair in UNCONFLICT_SET:
        if movement in pair:
            allowed.update(pair)
    cells = 3 if mechanism == 'flexible' and snapshot.largest_wait_direction(junction) == movement else 8
    return any(any(values[:cells]) for key, values in snapshot.occupancy[junction].items()
               if key not in allowed)


def soft_deceleration(speed, distance):
    # Author exhibition=True branch. Do not substitute fixed -3 or unused *10.
    front_distance = distance - 3.0
    return -100.0 if front_distance < 5 else -(speed ** 2) / (2 * front_distance + 1e-5)


def command(action, speed, distance, blocked, execution='common'):
    if action not in (0, 1) or not all(math.isfinite(float(x)) for x in (speed, distance)):
        raise ValueError('Invalid Stop/Go request or vehicle state')
    if execution not in ('common', 'author'):
        raise ValueError('Unknown execution contract')
    requested_acceleration = 100.0 if action == 1 and not blocked else soft_deceleration(speed, distance)
    acceleration = max(-3.0, min(3.0, requested_acceleration)) if execution == 'common' else requested_acceleration
    return dict(requested_action=int(action), shield_override=bool(action == 1 and blocked),
                author_acceleration=requested_acceleration, executed_acceleration=acceleration,
                target_speed=max(0.0, speed + acceleration))
