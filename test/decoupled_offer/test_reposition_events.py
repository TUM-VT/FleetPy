"""Audit serialized repositioning legs and the zero-duration arrival marker."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.fleetctrl.planning.VehiclePlan import RoutingTargetPlanStop, VehiclePlan
from src.misc.globals import G_PLANSTOP_STATES, VRL_STATES
from src.observer.request.RequestObserver import RequestObserver
from studies.decoupled_offer.collection.event_checks import check_event
from studies.decoupled_offer.collection.serialization import dumps, input_event, loads
from studies.decoupled_offer.validation.fixtures import make_sim


def _event(arrived, locked=False):
    """Drive a real vehicle to the final edge or exactly to its target at t=60."""
    controller = make_sim().operators[0]
    vehicle = controller.sim_vehicles[0]
    router = controller.routing_engine
    target = (3, None, None)
    plan = VehiclePlan(vehicle, 0, router, [RoutingTargetPlanStop(target, locked=locked)])
    controller.veh_plans[0] = plan
    vehicle.assign_vehicle_plan(controller._build_VRLs(plan, vehicle, 0), 0)

    def move(*args):
        vehicle.pos = target if arrived else (4, 3, 0.5)
        return 60 if arrived else -1

    with patch.object(vehicle, "_move", side_effect=move):
        _, _, passed, _ = vehicle.update_veh_state(0, 60)
    controller.sim_time = 60
    router.update_network(60)
    plan.update_plan(vehicle, 60, router, passed)
    fleet = controller.fleet_state_observer.observe(controller, 60)
    batch = RequestObserver().observe(fleet, (), {}, (), ())
    key = dict(collection_id="C", run_id="R", scenario_name="repo", op_id=0,
               sim_time=60, snapshot_id=batch.snapshot_id)
    edge_time = router.return_travel_costs_1to1((4, None, None), target)[1]
    return loads(dumps(input_event(key, "fixture", batch))), {(4, 3): edge_time}


class RepositionEventTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.moving, cls.edges = _event(False)
        cls.arrived, _ = _event(True)
        cls.locked, _ = _event(True, locked=True)
        cls.matrix = np.zeros((5, 5))

    def check(self, event):
        return check_event(event, self.matrix, self.matrix, 1.0, self.edges)

    def test_repositioning_is_one_stop_without_passenger_activity(self):
        for event in (self.moving, self.arrived, self.locked):
            original = deepcopy(event)
            counts = self.check(event)
            self.assertEqual(event, original)
            self.assertEqual(counts["stops"], 1)
            self.assertEqual(counts["edge_time_checks"], int(event is self.moving))
            for key in ("targets", "onboard", "effective_passengers", "in_progress", "exchanges"):
                self.assertEqual(counts[key], 0)
        for event, start in ((self.arrived, None), (self.locked, 60)):
            fleet = event["fleet_state"]
            self.assertEqual(fleet["vehicles"][0]["status"], VRL_STATES.REPO_TARGET.value)
            self.assertEqual(fleet["vehicle_plans"][0]["list_plan_stops"][0]["started_at"], start)

    def test_rejects_mismatched_drives_markers_and_stops(self):
        for part, key, value in (
            ("drive", "destination_pos", (4, None, None)), ("drive", "locked", True),
            ("drive", "rq_dict", {2: []}), ("marker", "rq_dict", {-1: [1]}),
            ("marker", "started", True), ("marker", "duration", 1),
            ("marker", "status", VRL_STATES.BOARDING.value),
            ("stop", "state", G_PLANSTOP_STATES.BOARDING.value), ("stop", "pos", (4, None, None)),
            ("stop", "boarding_dict", {1: [1]}), ("stop", "change_nr_pax", 1),
            ("stop", "direct_duration", 1), ("stop", "planned_departure_time", 100),
            ("stop", "started_at", 60), ("stop", "locked", True),
        ):
            event = deepcopy(self.moving)
            fleet = event["fleet_state"]
            drive, marker = fleet["vehicles"][0]["assigned_route"]
            stop = fleet["vehicle_plans"][0]["list_plan_stops"][0]
            dict(drive=drive, marker=marker, stop=stop)[part][key] = value
            with self.subTest(part=part, key=key), self.assertRaises(ValueError):
                self.check(event)

    def test_rejects_wrong_approach_and_extra_unlocked_target(self):
        event = deepcopy(self.moving)
        vehicle = event["fleet_state"]["vehicles"][0]
        vehicle["status"] = vehicle["assigned_route"][0]["status"] = VRL_STATES.ROUTE.value
        with self.assertRaisesRegex(ValueError, "approach"):
            self.check(event)
        event = deepcopy(self.moving)
        fleet = event["fleet_state"]
        fleet["vehicles"][0]["assigned_route"] *= 2
        fleet["vehicle_plans"][0]["list_plan_stops"] *= 2
        with self.assertRaisesRegex(ValueError, "single task"):
            self.check(event)

    def test_rejects_target_without_plan_stop(self):
        event = deepcopy(self.moving)
        event["fleet_state"]["vehicle_plans"][0]["list_plan_stops"].clear()
        with self.assertRaisesRegex(ValueError, "Missing plan stop"):
            self.check(event)

    def test_rejects_wrong_directed_edge_or_arrival_time(self):
        for edges, message in (({(3, 4): self.edges[4, 3]}, "Unknown directed edge"),
                               ({(4, 3): self.edges[4, 3] + 1}, "Travel time mismatch")):
            with self.assertRaisesRegex(ValueError, message):
                check_event(self.moving, self.matrix, self.matrix, 1.0, edges)

    def test_rejects_inconsistent_boundary_activity(self):
        for key, value in (("pos", (4, None, None)), ("cl_remaining_time", 1), ("cl_start_time", 59)):
            event = deepcopy(self.arrived)
            event["fleet_state"]["vehicles"][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Inconsistent arrival"):
                self.check(event)
        for source, start in ((self.arrived, 60), (self.locked, None)):
            event = deepcopy(source)
            event["fleet_state"]["vehicle_plans"][0]["list_plan_stops"][0]["started_at"] = start
            with self.assertRaisesRegex(ValueError, "Inconsistent arrival"):
                self.check(event)
