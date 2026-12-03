import numpy as np
from src.ml_gym.Observers import AbstractObserver


class TravelTimeMatrixObserver(AbstractObserver):
    def __init__(self, zone_order: list = None):
        super().__init__()
        self.zone_order = zone_order

    def observe(self, fleetpy_module, event, **kwargs):
        self.extract_modules(fleetpy_module, event)
        zone_system = self.zone_system

        if self.zone_order is None:
            zones = sorted(z for z in zone_system.get_all_zones() if z != -1)
        else:
            zones = self.zone_order
        Z = len(zones)
        tt_matrix, dist_matrix = np.zeros((Z, Z)), np.zeros((Z, Z))

        # Select a fixed centroid node for each zone
        centroids = {z: min(zone_system.zone_centroids[z]) for z in zones}

        for i_idx, i in enumerate(zones):
            for j_idx, j in enumerate(zones):
                if i == j:
                    continue

                o, d = (centroids[i], None, None), (centroids[j], None, None)
                _, tt, dist = self.network.return_travel_costs_1to1(o, d)
                tt_matrix[i_idx, j_idx], dist_matrix[i_idx, j_idx] = tt, dist

        return {"tt_matrix": tt_matrix, "dist_matrix": dist_matrix, "sim_time": self.fleet_controller.sim_time}