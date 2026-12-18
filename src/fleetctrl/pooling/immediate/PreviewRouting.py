"""Use the live point-to-point router for insertion estimates without advancing it."""

import math


class PreviewRouting:
    """Expose only the route query used by PlanRequest, VehiclePlan and scoring."""

    def __init__(self, routing_engine):
        self._routing_engine = routing_engine

    def return_travel_costs_1to1(self, origin_position, destination_position):
        costs = self._routing_engine.return_travel_costs_1to1(origin_position, destination_position)
        cost, time, distance = costs
        # Native routers use three positive infinities for an unreachable
        # pair. Let normal feasibility checks rule out this leg. Corrupt
        # values must fail before boarding times or cost filters hide them.
        if not (0 <= cost < math.inf and 0 <= time < math.inf and 0 <= distance < math.inf):
            if not cost == time == distance == math.inf:
                raise ValueError(f"Invalid route from {origin_position} to {destination_position}: {costs}")
        return costs
