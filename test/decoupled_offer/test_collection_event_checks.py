"""Audit pre-choice inputs independently of the offer, dispatch and label files."""

from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import numpy as np

from src.misc.globals import G_DIR_NETWORK
from studies.decoupled_offer.collection.event_checks import check_event
from studies.decoupled_offer.collection.serialization import dumps, input_event, loads
from studies.decoupled_offer.validation.fixtures import DEMAND, make_sim


class CollectionEventTest(TestCase):
    @classmethod
    def setUpClass(cls):
        sim = make_sim(DEMAND / "shared.csv", vehicle_type="default_vehtype", end=660, observe_requests=True)
        base = Path(sim.dir_names[G_DIR_NETWORK]) / "base"

        def costs(name):
            # The example matrices only cover the OD nodes. Keep rows for all
            # intermediate vehicle positions without building a full OD table.
            table = np.load(base / name, allow_pickle=False)
            result = np.full((len(sim.routing_engine.nodes), table.shape[1]), np.nan)
            result[:len(table)] = table
            return result

        cls.tt, cls.distance = costs("tt_matrix.npy"), costs("dis_matrix.npy")
        cls.events = {}
        for t in range(0, 660, 60):
            sim.step(t)
            batch = sim.broker.last_request_batch
            key = dict(collection_id="C", run_id="R", scenario_name="shared", op_id=0,
                       sim_time=t, snapshot_id=batch.snapshot_id)
            cls.events[t] = loads(dumps(input_event(key, "fixture", batch)))

    def check(self, event):
        return check_event(event, self.tt, self.distance, 1.0)

    def test_in_progress_exchange_counts_departing_load_once(self):
        original = deepcopy(self.events)
        checks = {t: self.check(event) for t, event in self.events.items()}
        self.assertEqual(self.events, original)
        self.assertEqual(checks[0]["od_checks"], 4)
        self.assertEqual(checks[60]["edge_positions"], 1)
        self.assertEqual(checks[60]["old_context"], 2)
        vehicle = self.events[300]["fleet_state"]["vehicles"][0]
        self.assertGreater(sum(x["nr_pax"] for x in vehicle["pax"]), vehicle["max_pax"])
        self.assertEqual(checks[300]["active_exchanges"], 1)
        self.assertEqual(checks[300]["remaining_time_values"], 1)
        self.assertEqual(checks[300]["effective_passengers"], 2)
        for row in checks.values():
            self.assertEqual(row["onboard"] + row["waiting"], row["active_requests"])

    def test_occupied_edge_uses_directed_section_time_before_shortest_paths(self):
        event = deepcopy(self.events[60])
        fleet = event["fleet_state"]
        first = fleet["vehicle_plans"][0]["list_plan_stops"][0]
        dest = first["pos"][0]
        # Replace the edge with one leading directly into the first stop. The
        # shortest path between the same endpoints can have a different cost.
        fleet["vehicles"][0]["pos"] = (4, dest, 0.5)
        section_time = 2 * (first["planned_arrival_time"] - event["sim_time"])
        edges = {(4, dest): section_time}
        self.assertNotEqual(section_time, self.tt[4, dest])
        counts = check_event(event, self.tt, self.distance, 1.0, edges)
        self.assertEqual(counts["edge_time_checks"], 1)
        self.assertEqual(counts["node_time_checks"], counts["stops"] - 1)
        with self.assertRaisesRegex(ValueError, "Travel time mismatch"):
            check_event(event, self.tt, self.distance, 1.0, {(4, dest): section_time + 2})
        with self.assertRaisesRegex(ValueError, "Unknown directed edge"):
            check_event(event, self.tt, self.distance, 1.0, {(dest, 4): section_time})

    def test_rejects_leaked_and_stale_request_data(self):
        for key, value in (("offer", {}), ("source_snapshot_id", "batch:0:60"), ("init_direct_tt", 1),
                           ("init_direct_td", 1), ("o_pos", (-1, None, None)), ("t_do_latest", 1)):
            event = deepcopy(self.events[0])
            event["prediction_requests"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(event)
        event = deepcopy(self.events[60])
        event["reoptimization_requests"][0]["t_pu_latest"] += 1
        with self.assertRaisesRegex(ValueError, "current limits"):
            self.check(event)
        with self.assertRaisesRegex(ValueError, "factor"):
            check_event(self.events[0], self.tt, self.distance, 2.5)

    def test_rejects_invalid_plans_and_activity(self):
        for key, value in (("cl_remaining_time", -1), ("max_pax", 1), ("pos", (0, 1, 1.2)),
                           ("pax", []), ("assigned_route", [])):
            event = deepcopy(self.events[300])
            event["fleet_state"]["vehicles"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(event)
        for key, value in (("change_nr_pax", 99), ("boarding_dict", {}), ("locked", False),
                           ("max_trip_time_dict", {}), ("planned_departure_time", 100)):
            event = deepcopy(self.events[300])
            event["fleet_state"]["vehicle_plans"][0]["list_plan_stops"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(event)
        event = deepcopy(self.events[60])
        event["fleet_state"]["vehicles"][0]["cl_remaining_time"] = 1
        with self.assertRaisesRegex(ValueError, "driving"):
            self.check(event)
        event = deepcopy(self.events[60])
        event["fleet_state"]["vehicles"][0]["assigned_route"][0]["destination_pos"] = (18, None, None)
        with self.assertRaisesRegex(ValueError, "destination"):
            self.check(event)
