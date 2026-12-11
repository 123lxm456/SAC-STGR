"""Author Env.py: 100m RV queues, floor-indexed occupancy and ego rotation.

Public 30m metrics and shared Env observations are deliberately not modified.
"""
import numpy as np

KEYWORDS = ('topstraight', 'topleft', 'rightstraight', 'rightleft',
            'bottomstraight', 'bottomleft', 'leftstraight', 'leftleft')
EPSILON = 1e-5


def rotated_order(movement):
    index = KEYWORDS.index(movement)
    # Author source uses modulo 7: documented eight-direction bug correction.
    return KEYWORDS[index:] + KEYWORDS[:index]


class AuthorSnapshot:
    def __init__(self, junctions, queues, waits, occupancy):
        self.junctions, self.queues = junctions, queues
        self.waits, self.occupancy = waits, occupancy

    @classmethod
    def capture(cls, env):
        queues = {j: {k: 0 for k in KEYWORDS} for j in env.junction_list}
        samples = {j: {k: [] for k in KEYWORDS} for j in env.junction_list}
        occupancy = {j: {k: [0] * 10 for k in KEYWORDS} for j in env.junction_list}
        present = set(env.sumo_interface.tc.vehicle.getIDList())
        for vehicle in env.vehicles:
            if vehicle.id not in present or not vehicle.road_id:
                continue
            if vehicle.road_id.startswith(':'):
                junction = vehicle.road_id[1:].rsplit('_', 1)[0]
                direction, label = env.map.qurey_inner_edge_direction(vehicle.road_id, vehicle.lane_index)
                movement = (label or '') + (direction or '')
                if junction in occupancy and movement in KEYWORDS:
                    length = env.map.edge_length(vehicle.road_id)
                    if length <= 0:
                        raise ValueError('Nonpositive internal lane length')
                    cell = min(max(int(10 * vehicle.laneposition / length), 0), 9)
                    occupancy[junction][movement][cell] = 1
            elif vehicle.type == 'RL':
                junction, movement = env.map.get_veh_moving_direction(vehicle)
                if (isinstance(junction, str) and junction in queues and movement in KEYWORDS
                        and env.map.get_distance_to_intersection(vehicle) <= 100):
                    queues[junction][movement] += 1
                    samples[junction][movement].append(env.veh_waiting_juncs[vehicle.id][junction])
        waits = {j: {k: float(np.mean(samples[j][k])) if samples[j][k] else 0.0
                     for k in KEYWORDS} for j in env.junction_list}
        return cls(tuple(env.junction_list), queues, waits, occupancy)

    def encode(self, junction, movement):
        order = rotated_order(movement)
        maximum = max(self.queues[junction].values()) + EPSILON
        result = np.asarray(
            [self.queues[junction][k] / maximum for k in order] +
            [min(200.0, max(0.0, self.waits[junction][k])) / 200.0 for k in order] +
            [value for k in order for value in self.occupancy[junction][k]], dtype=np.float32)
        if result.shape != (96,) or not np.isfinite(result).all():
            raise ValueError('Invalid author observation')
        return result

    def largest_wait_direction(self, junction):
        # Preserve source >= tie handling: last direction wins, including zeros.
        largest, selected = 0.0, None
        for key in KEYWORDS:
            if self.waits[junction][key] >= largest:
                largest, selected = self.waits[junction][key], key
        return selected
