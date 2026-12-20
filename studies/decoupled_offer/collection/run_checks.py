"""Cross-check Manhattan demand, observations and service without running FleetPy."""

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from .manifest import file_sha256
from .serialization import RUN_KEYS, iter_records


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed {path.name} at row {reader.line_num}")
            yield row


def _ids(text):
    return [int(value) for value in text.split(";")] if text else []


def _demand(path, times, counts):
    """Preserve file order within each time bin, as in Demand.load_demand_file."""
    batches = {t: {} for t in times}
    seen = set()
    for row in _rows(path):
        rid, t, origin, destination = (int(row[k]) for k in ("request_id", "rq_time", "start", "end"))
        if not times.start <= t < times.stop:
            counts["outside_window"] += 1
        elif origin == destination:
            counts["same_node"] += 1
        else:
            if rid in seen:
                raise ValueError(f"Duplicate demand ID {rid}")
            seen.add(rid)
            batches[t - t % times.step][rid] = origin, destination, int(row.get("number_passenger", 1))
    return batches


def _vehicle_events(path, users, fleet_size, counts):
    """Recover pickup, drop-off and end of alighting from the vehicle log."""
    passengers = defaultdict(set)
    pickups, dropoffs = {}, {}
    if path.exists():
        for leg in _rows(path):
            vid = int(leg["vehicle_id"])
            t, end = float(leg["start_time"]), float(leg["end_time"])
            if leg["operator_id"] != "0" or not 0 <= vid < fleet_size or not 0 <= t <= end < math.inf:
                raise ValueError(f"Invalid activity on vehicle {vid} at {t}")
            counts["vehicle_activities"] += 1
            boarding, alighting = _ids(leg["rq_boarding"]), _ids(leg["rq_alighting"])
            if (boarding or alighting) and (leg["status"] != "boarding" or leg["start_pos"] != leg["end_pos"]):
                raise ValueError(f"Invalid stop on vehicle {vid} at {t}")
            for rid in boarding:
                if rid not in users or rid in pickups or leg["start_pos"] != users[rid]["start"]:
                    raise ValueError(f"Invalid boarding for {rid} at {t}")
                pickups[rid] = vid, t
                passengers[vid].add(rid)
            # Native occupancy still includes passengers alighting at this stop.
            raw = _ids(leg["rq_on_board"])
            if (set(raw) != passengers[vid] or len(raw) != len(passengers[vid])
                    or sum(int(users[r]["number_passenger"]) for r in raw) != int(leg["occupancy"])):
                raise ValueError(f"Occupancy mismatch on vehicle {vid} at {t}")
            for rid in alighting:
                if rid not in passengers[vid] or leg["start_pos"] != users[rid]["end"] or t < pickups[rid][1]:
                    raise ValueError(f"Invalid alighting for {rid} at {t}")
                dropoffs[rid] = t, end
                passengers[vid].remove(rid)
    if pickups.keys() != dropoffs.keys():
        raise ValueError("Missing alighting events")
    return {rid: (*pickup, *dropoffs[rid]) for rid, pickup in pickups.items()}


def _quote(row, user, fleet_size):
    """Independently identify valid offers from the native passenger record."""
    rid, native = row["rid_struct"], user["offers"]
    if native.startswith("0:rejection_reason:"):
        if (row["valid_offer"] != "0" or native != "0:rejection_reason:" + row["rejection_reason"]
                or any(row[k] for k in ("wait_s", "ride_s", "fare", "preview_vid", "choice"))):
            raise ValueError(f"Invalid rejection for {rid}")
        return False
    expected = f"0:t_wait:{row['wait_s']};t_drive:{row['ride_s']};fare:{row['fare']}"
    if (native != expected or row["valid_offer"] != "1" or row["rejection_reason"]
            or not 0 <= int(row["preview_vid"]) < fleet_size
            or not all(0 <= float(row[k]) < math.inf for k in ("wait_s", "ride_s", "fare"))
            or row["choice"] not in ("0", "-1")):
        raise ValueError(f"Invalid initial offer for {rid}")
    return True


def _service(label, quote, user, actual, target, time, end, counts):
    """Join through IDs. Recompute durations directly from vehicle activities."""
    rid = label["rid_struct"]
    booked = actual is not None
    status = "completed" if booked else "passenger_declined" if target else "no_service"
    chosen = float(user["chosen_operator_id"]) if user["chosen_operator_id"] else None
    if (chosen != (float(quote["choice"]) if target else None) or (chosen == 0) != booked
            or quote["admitted"] != str(int(booked)) or label["status"] != status
            or label["source_snapshot_id"] != (quote["snapshot_id"] if target else "")
            or any(label[k] != str(int(booked)) for k in ("admitted", "completed", "wait_valid", "ride_valid"))):
        raise ValueError(f"Invalid decision or label status for {rid}")
    counts[status] += 1
    if not booked:
        if (any(user[k] for k in ("operator_id", "vehicle_id", "pickup_time", "dropoff_time"))
                or any(label[k] for k in ("vehicle_id", "pickup_time", "dropoff_time", "wait_s", "ride_s"))
                or label["tail_pickup"] != "0" or label["tail_dropoff"] != "0"):
            raise ValueError(f"Unexpected service for {rid}")
        return
    vid, pu, do, _ = actual
    values = dict(pickup_time=pu, dropoff_time=do, wait_s=pu - time, ride_s=do - pu)
    if (not time <= pu <= do or float(user["operator_id"]) != 0 or float(user["fare"]) != float(quote["fare"])
            or float(user["vehicle_id"]) != vid or float(label["vehicle_id"]) != vid
            or not abs(float(user["pickup_time"]) - pu) <= 1e-6
            or not abs(float(user["dropoff_time"]) - do) <= 1e-6
            or not all(abs(float(label[k]) - v) <= 1e-6 for k, v in values.items())
            or label["tail_pickup"] != str(int(pu >= end)) or label["tail_dropoff"] != str(int(do >= end))):
        raise ValueError(f"Invalid vehicle or service times for {rid}")
    counts.update(tail_pickups=int(pu >= end), tail_dropoffs=int(do >= end), zero_wait=int(pu == time))


class _ServiceBounds:
    """Track rounded FleetPy violations separately from fractional overruns."""

    def __init__(self):
        self.stats = dict(bounds_checked=0, continuous_overruns=0,
                          native_overruns=0, native_max_excess_s=0.0, native_overrun_ids=[],
                          continuous_only_overruns=0, continuous_only_max_excess_s=0.0,
                          continuous_only_overrun_ids=[])

    def check(self, request, pu, do):
        earliest, latest = request["t_pu_earliest"], request["t_pu_latest"]
        max_ride, dropoff = request["max_trip_time"], request["t_do_latest"]
        self.stats["bounds_checked"] += 1
        continuous = max(earliest - pu, pu - latest, do - pu - max_ride, do - dropoff)
        if continuous <= 1e-6:
            return
        self.stats["continuous_overruns"] += 1
        # PlanStop rounds the absolute arrival bound, including actual pickup.
        native = max(math.floor(earliest) - pu, pu - math.ceil(latest),
                     do - min(math.ceil(pu + max_ride), math.ceil(dropoff)))
        category, excess = ("native", native) if native > 1e-6 else ("continuous_only", continuous)
        self.stats[category + "_overruns"] += 1
        key = category + "_max_excess_s"
        self.stats[key] = max(self.stats[key], excess)
        examples = self.stats[category + "_overrun_ids"]
        if len(examples) < 5:
            examples.append(request["rid_struct"])


class RunChecks:
    """Consume ordered batch projections from independently decoded input events.

    The pilot uses integer IDs, BasicRequest, node-to-node trips and waiting-only
    relaxation. AM eligibility is checked online. Here we verify its consequences
    against previous assignments, original windows and actual service.
    """

    def __init__(self, directory, case):
        root = Path(directory)
        self.manifest = manifest = json.loads((root / "manifest.json").read_text())
        self.summary = json.loads((root / "summary.json").read_text())
        self.params = case["params"]
        self.size = case["fleet"]
        self.times = range(*(self.params[k] for k in ("start_time", "end_time", "time_step")))
        self.bounds = _ServiceBounds()
        self.counts = Counter(enquiries=0, targets=0, completed=0, passenger_declined=0, no_service=0,
                              tail_pickups=0, tail_dropoffs=0, zero_wait=0, widened_deadlines=0,
                              vehicle_activities=0, outside_window=0, same_node=0, inserted_beyond_wait=0)
        source = Path(case["demand_dir"]) / self.params["rq_file"]
        keys = ("scenario_name", "start_time", "end_time", "time_step")
        if (any(manifest[k] != self.params[k] for k in keys) or manifest["op_id"] != 0
                or manifest["fleet"]["size"] != self.size or manifest["travel_time_factor"] != case["factor"]
                or source.name != manifest["demand"]["name"] or file_sha256(source) != manifest["demand"]["sha256"]):
            raise ValueError("Pilot manifest differs from the case or demand file")
        self.arrivals = _demand(source, self.times, self.counts)
        bins = [len(batch) for batch in self.arrivals.values()]
        total = sum(bins)
        if (total != manifest["demand"]["requests"] or total != case.get("requests", total)
                or bins != case.get("counts", bins)):
            raise ValueError("Pilot demand counts disagree")
        self.users = {}
        path = root / "standard/1_user-stats.csv"
        if path.exists():
            for user in _rows(path):
                rid = int(user["request_id"])
                if rid in self.users:
                    raise ValueError(f"Duplicate passenger {rid}")
                self.users[rid] = user
        self.service = _vehicle_events(root / "standard/2-0_op-stats.csv", self.users, self.size, self.counts)
        self.enquiries = iter_records(root / "audit/enquiries.jsonl.gz")
        self.dispatch = iter_records(root / "audit/dispatch.jsonl.gz")
        self.offers = _rows(root / "outcomes/offers.csv")
        self.labels = _rows(root / "outcomes/labels.csv")
        self.previous = {}
        self.expected = {}

    def _arrival(self, key, rid, od, prediction):
        user = self.users.pop(rid, None)
        quote, label = next(self.offers, None), next(self.labels, None)
        time = key["sim_time"]
        origin, destination, n = od
        if (user is None or float(user["rq_time"]) != time or float(user["decision_time"]) != time
                or user["start"] != f"{origin};-1;-1" or user["end"] != f"{destination};-1;-1"
                or int(user["number_passenger"]) != n):
            raise ValueError(f"Missing or mismatched passenger {rid} at {time}")
        if any(row is None or row["rid_struct"] != str(rid) or any(row[k] != str(v) for k, v in key.items())
               for row in (quote, label)):
            raise ValueError(f"Missing or mismatched offer or label for {rid} at {time}")
        target = _quote(quote, user, self.size)
        if target != (prediction is not None):
            raise ValueError(f"Prediction membership mismatch for {rid}")
        _service(label, quote, user, self.service.get(rid), target, time, self.times.stop, self.counts)
        if target:
            p = self.params
            direct = float(user["direct_route_travel_time"])
            limit = (direct + p["op_const_boarding_time"]) * (100 + p["op_max_detour_time_factor"]) / 100
            earliest = time + p["op_min_wait_time"]
            deadline = earliest + p["op_max_wait_time"]
            expected = dict(rid=rid, rq_time=time, nr_pax=n, o_pos=(origin, None, None),
                            d_pos=(destination, None, None), source_snapshot_id=key["snapshot_id"],
                            t_pu_earliest=earliest, t_pu_latest=deadline)
            if (any(prediction[k] != v for k, v in expected.items()) or prediction["init_direct_tt"] != direct
                    or prediction["init_direct_td"] != float(user["direct_route_distance"])
                    or not abs(prediction["max_trip_time"] - limit) <= 1e-6
                    or not abs(prediction["t_do_latest"] - deadline - limit) <= 1e-6):
                raise ValueError(f"Invalid first prediction for {rid}")
        if quote["choice"] == "0":
            self.expected[rid] = prediction
            return int(quote["preview_vid"])
        return None

    def _carry_over(self, event, waiting):
        time = event["sim_time"]
        active = set(event["active_ids"])
        onboard, locked = set(event["onboard_ids"]), set(event["locked_ids"])
        plans = event["planned_vids"]
        if (len(active) != len(event["active_ids"]) or plans.keys() != active
                or not active <= self.previous.keys() or not (onboard | locked) <= active
                or not waiting <= active - onboard
                or event["reoptimization_request_ids"] != [r for r in event["active_ids"] if r in waiting]):
            raise ValueError(f"Inconsistent active or waiting requests at {time}")
        for rid, vid in self.previous.items():
            vehicle, pickup, _, end = self.service[rid]
            # The passenger stays active until the alighting stop finishes.
            # At exact clock boundaries assignment can precede same-time boarding.
            if rid not in active:
                if end > time + 1e-6 or vehicle != vid:
                    raise ValueError(f"Incorrect final assignment for {rid} at {time}")
                del self.expected[rid]
            elif (end < time - 1e-6 or plans[rid] != vid
                  or (rid in onboard and (vehicle != vid or pickup > time + 1e-6))
                  or (rid not in onboard and pickup < time - 1e-6)):
                raise ValueError(f"Incorrect previous assignment or boarding for {rid} at {time}")
        for row in event["reoptimization_requests"]:
            rid = row["rid_struct"]
            if row != self.expected[rid]:
                raise ValueError(f"Incorrect source or effective constraints for {rid} at {time}")
        self.previous = plans
        self.counts.update(active_rows=len(active), onboard_rows=len(onboard), locked_rows=len(locked),
                           waiting_without_reoptimization=len(active - onboard - waiting))

    def _assignment(self, result, admitted, waiting, onboard, time):
        am, final = result["am_assignments"], result["assignments"]
        queue = sorted(admitted.keys() - am.keys())
        reassigned = {rid for rid, vid in self.previous.items() if am.get(rid) != vid}
        if (result["admitted"] != list(admitted) or not self.previous.keys() <= am.keys()
                or not reassigned <= waiting
                or final.keys() != self.previous.keys() | admitted.keys()
                or not all(type(v) is int and 0 <= v < self.size for v in final.values())
                or not am.items() <= final.items() or [item["rid"] for item in result["insertions"]] != queue):
            raise ValueError(f"Incorrect booking, AM or final assignments at {time}")
        # Later insertions on this vehicle must appear only in later pickup orders.
        pending = defaultdict(set)
        if queue:
            for rid, vid in am.items():
                if rid not in onboard:
                    pending[vid].add(rid)
        for item in result["insertions"]:
            rid, vid = item["rid"], item["vid"]
            pending[vid].add(rid)
            order, level, deadline = item["pickup_order"], item["search_level"], item["pickup_deadline"]
            request = self.expected[rid]
            if (final[rid] != vid or len(order) != len(set(order)) or set(order) - onboard != pending[vid]
                    or any(final.get(other) != vid for other in order)
                    or level not in ("original", "configured", "unlimited_wait")
                    or item["retried_without_wait"] != (level == "unlimited_wait")
                    or not request["t_pu_latest"] <= deadline < math.inf):
                raise ValueError(f"Invalid insertion of {rid} at {time}")
            self.expected[rid] = dict(request, t_pu_latest=deadline, t_do_latest=deadline + request["max_trip_time"])
            self.counts["widened_deadlines"] += int(deadline > request["t_pu_latest"])
            self.counts["inserted_beyond_wait"] += int(self.service[rid][1] > request["t_pu_latest"] + 1e-6)
        # Compare actual service once per booking, after all insertions have
        # installed the effective pickup and corresponding drop-off deadlines.
        for rid in admitted:
            _, pickup, dropoff, _ = self.service[rid]
            self.bounds.check(self.expected[rid], pickup, dropoff)
        self.counts.update(reassignments=len(reassigned), insertions=len(queue), admitted=len(admitted),
                           changed_preview_vehicle=sum(final[r] != v for r, v in admitted.items()))
        self.previous = final

    def update(self, event):
        """Check one projected batch in time order, without retaining its fleet."""
        i = self.counts["batches"]
        if i >= len(self.times):
            raise ValueError("Unexpected event beyond the collection window")
        time = self.times[i]
        key = {k: self.manifest[k] for k in RUN_KEYS}
        key.update(sim_time=time, snapshot_id=f"batch:0:{time}")
        enquiry, result = next(self.enquiries, None), next(self.dispatch, None)
        arrivals = self.arrivals.pop(time)
        if (any(row is None or any(row[k] != v for k, v in key.items()) for row in (event, enquiry, result))
                or event["network_version"] != self.manifest["network_version"]
                or enquiry["new_request_ids"] != list(arrivals)):
            raise ValueError(f"Incorrect event key or demand order at {time}")
        predictions = {r["rid_struct"]: r for r in event["prediction_requests"]}
        waiting = {r["rid_struct"] for r in event["reoptimization_requests"]}
        if (len(predictions) != len(event["prediction_requests"])
                or len(waiting) != len(event["reoptimization_requests"])
                or list(predictions) != [rid for rid in arrivals if rid in predictions]
                or list(predictions) != event["prediction_request_ids"]
                or event["reoptimization_request_ids"] != [r["rid_struct"] for r in event["reoptimization_requests"]]
                or not predictions.keys().isdisjoint(waiting)):
            raise ValueError(f"Incorrect prediction or reoptimization order at {time}")
        self._carry_over(event, waiting)
        admitted = {}
        for rid, od in arrivals.items():
            preview = self._arrival(key, rid, od, predictions.get(rid))
            if preview is not None:
                admitted[rid] = preview
        self._assignment(result, admitted, waiting, set(event["onboard_ids"]), time)
        self.counts.update(batches=1, enquiries=len(arrivals), targets=len(predictions),
                           reoptimization_rows=len(waiting), empty_batches=int(not arrivals),
                           all_rejected_batches=int(bool(arrivals) and not predictions))

    def finish(self):
        """Require complete consumption, including services drained after the last batch."""
        streams = (self.enquiries, self.dispatch, self.offers, self.labels)
        if self.arrivals or self.users or any(next(stream, None) is not None for stream in streams):
            raise ValueError("Unmatched input, passenger, audit or outcome records")
        if any(self.service[r][0] != v for r, v in self.previous.items()):
            raise ValueError("Tail vehicle differs from the final assignment")
        if (self.counts["completed"] != len(self.service) or self.bounds.stats["bounds_checked"] != len(self.service)
                or any(self.counts[k] != v for k, v in self.summary["counts"].items())):
            raise ValueError("Pilot totals differ from the run summary")
        return {**self.counts, **self.bounds.stats}
