"""Reconcile Manhattan demand, initial offers, user records and completed vehicle legs.

Read each CSV once. Keep one compact record per request and the current
manifest and last endpoint per vehicle. No route or trajectory history is kept.
"""
from array import array
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
from typing import NamedTuple


EPS = 1e-6
VEHICLES = Path(__file__).resolve().parents[3] / "data" / "vehicles"


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite number {text!r}")
    return value


def _integer(text):
    # Pandas can serialize integral IDs as floats when other rows are blank.
    try:
        return int(text)
    except ValueError:
        value = Decimal(text)
        if not value.is_finite() or value != value.to_integral_value():
            raise ValueError(f"Nonintegral value {text!r}")
        return int(value)


def _optional(text, parse=_number):
    return None if text.strip().lower() in ("", "none", "null", "nan", "<na>") else parse(text)


def _position(text):
    parts = text.split(";")
    node = _integer(parts[0])
    if len(parts) == 1:
        return node
    _, dest, pos = parts
    dest, pos = _integer(dest), _number(pos)
    return node if dest == -1 and pos == -1 else (node, dest, pos)


def _ids(text):
    return _optional(text, lambda s: [_integer(x) for x in s.split(";") if x.strip()]) or []


def _distribution(values):
    """Linear interpolation between consecutive order statistics, in seconds."""
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    result = dict(n=len(values), mean=math.fsum(values) / len(values), min=ordered[0], max=ordered[-1])
    for percentile in (50, 90, 95, 99):
        index = (len(ordered) - 1) * percentile / 100
        low = int(index)
        result[f"p{percentile}"] = ordered[low] + (ordered[math.ceil(index)] - ordered[low]) * (index - low)
    return result


class _Offer(NamedTuple):
    choice: str
    wait: float | None
    ride: float | None
    fare: int | None
    preview_vid: int | None
    am_vid: int | None
    batch_vid: int | None
    inserted: int
    latest_pickup: float | None
    max_ride: float | None
    latest_dropoff: float | None


@dataclass(slots=True)
class _Trip:
    raw: float
    time: int
    origin: int
    destination: int
    pax: int
    earliest: float
    offer: _Offer | None = None
    final_vid: int | None = None
    user: bool = False
    vid: int | None = None
    pu: float | None = None
    do: float | None = None
    paid: int | None = None
    boarding: float | None = None
    alighting: float | None = None
    alighting_end: float | None = None


def _same_offer(text, offer):
    operator, _, fields = text.partition(":")
    if _integer(operator) != 0:
        return False
    pairs = [part.split(":", 1) for part in fields.split(";")]
    data = {k.strip(): v.strip() for k, v in pairs}
    if len(data) != len(pairs):
        return False
    if offer.choice == "no_service":
        return data == {"rejection_reason": "no_vehicle_available"}
    return (set(data) == {"t_wait", "t_drive", "fare"} and _integer(data["fare"]) == offer.fare
            and abs(_number(data["t_wait"]) - offer.wait) <= EPS
            and abs(_number(data["t_drive"]) - offer.ride) <= EPS)


class _Audit:
    def __init__(self, case, violations):
        self.params = case["params"]
        self.start, self.end = self.params["start_time"], self.params["end_time"]
        self.step = self.params["time_step"]
        self.vehicles = range(case["fleet"])
        self.trips = {}
        self.onboard = defaultdict(set)
        self.last = {}
        self.capacities = {}
        self.minimum_soc = None
        self.checks, self.findings = {}, []
        self.violations = violations
        self.source, self.line = "", 0
        self.counts = Counter(dict.fromkeys((
            "requests", "offers", "users", "accepted", "no_service", "refusals", "served", "inserted",
            "legs", "boardings", "alightings", "tail_pickups", "tail_dropoffs", "tail_alighting_ends",
            "inserted_beyond_wait",
            "native_overruns", "continuous_overruns", "continuous_pickup", "continuous_ride",
            "continuous_dropoff", "preview_to_batch_changes", "batch_to_actual_changes", "vehicle_changes",
            "exchanges", "overlapping_exchanges", "peak_passengers", "peak_recorded_occupancy",
            "distance_m", "fare_collected", "different_wait", "different_ride"), 0))

    def check(self, key, passed, context):
        if not passed:
            if self.checks.get(key, True):
                self.findings.append(f"{key} failed in {self.source} at row {self.line} for {context!r}.")
            self.violations.writerow(("error", key, self.source, self.line, context))
        self.checks[key] = self.checks.get(key, True) and bool(passed)

    def read(self, path, consume):
        self.source, self.line = path.name, 1
        if not path.is_file():
            self.check("required_files", False, str(path))
            return
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, skipinitialspace=True)
            reader.fieldnames = [name.strip() for name in reader.fieldnames or []]
            self.check("headers", bool(reader.fieldnames) and len(set(reader.fieldnames)) == len(reader.fieldnames),
                       reader.fieldnames)
            for row in reader:
                self.line = reader.line_num
                try:
                    if None in row or None in row.values():
                        raise ValueError("CSV row length differs from its header")
                    consume(row)
                except (KeyError, ValueError, TypeError, InvalidOperation, OverflowError, OSError) as exc:
                    self.check("parse", False, (row.get("rid", row.get("request_id", row.get("vehicle_id"))),
                                                str(exc)))

    def demand(self, row):
        raw = _number(row["rq_time"])
        if not self.start <= raw < self.end:
            return
        origin, dest = _position(row["start"]), _position(row["end"])
        if origin == dest:
            return
        rid = _integer(row["request_id"])
        self.counts["requests"] += 1
        self.check("unique_inputs", rid not in self.trips, rid)
        pax = _integer(row.get("number_passenger", "1"))
        self.check("party_size", pax > 0, (rid, pax))
        t = math.floor(raw / self.step) * self.step
        earliest = _optional(row.get("earliest_pickup_time", ""))
        earliest = (math.floor(earliest / self.step) * self.step if earliest
                    else t + (self.params.get("user_min_wait_time") or 0))
        earliest = max(earliest, t + (self.params.get("op_min_wait_time") or 0))
        self.trips.setdefault(rid, _Trip(raw, t, origin, dest, pax, earliest))

    def offer(self, row):
        rid = _integer(row["rid"])
        self.counts["offers"] += 1
        trip = self.trips.get(rid)
        self.check("unique_offers", trip is not None and trip.offer is None, rid)
        if not trip or trip.offer is not None:
            return
        choice = row["choice"].strip()
        if choice != "no_service":
            choice = str(_integer(choice))
        q = _Offer(choice, _optional(row["wait"]), _optional(row["ride"]), _optional(row["fare"], _integer),
                   *(_optional(row[k], _integer) for k in ("preview_vid", "am_vid", "batch_vid")),
                   _optional(row["inserted"], _integer) or 0,
                   *(_optional(row[k]) for k in ("latest_pickup", "max_ride", "latest_dropoff")))
        trip.offer = q
        self.check("offer_time", _integer(row["time"]) == trip.time, (rid, trip.time, row["time"]))
        self.check("decision", choice in ("0", "-1", "no_service"), (rid, choice))
        if choice == "no_service":
            self.counts["no_service"] += 1
            self.check("rejection", all(x is None for x in q[1:5]), (rid, q))
        else:
            self.check("valid_offer", q.preview_vid in self.vehicles and all(x is not None and x >= 0
                       for x in (q.wait, q.ride, q.fare)), (rid, q))
            max_wait = self.params.get("op_max_wait_time")
            if max_wait is not None and q.wait is not None:
                self.check("preview_window", math.floor(trip.earliest) - EPS <= trip.time + q.wait
                           <= math.ceil(trip.earliest + max_wait) + EPS, (rid, trip.time, trip.earliest, q.wait))
        if choice != "0":
            self.counts["refusals"] += int(choice == "-1")
            self.check("no_assignment", not q.inserted and all(x is None for x in (q.am_vid, q.batch_vid, *q[8:])),
                       (rid, q))
            return
        self.counts["accepted"] += 1
        self.counts["inserted"] += int(q.inserted == 1)
        self.counts["preview_to_batch_changes"] += int(q.preview_vid != q.batch_vid)
        self.check("first_assignment", q.batch_vid in self.vehicles and q.inserted in (0, 1)
                   and q.am_vid == (None if q.inserted else q.batch_vid), (rid, q))
        self.check("commitment", all(x is not None for x in q[8:]) and q.max_ride > 0
                   and q.latest_pickup >= math.floor(trip.earliest)
                   and abs(q.latest_dropoff - q.latest_pickup - q.max_ride) <= EPS, (rid, q))

    def changes(self, path):
        """Replay the recorded vehicle changes while keeping the first commitment intact."""
        for trip in self.trips.values():
            if trip.offer and trip.offer.choice == "0":
                trip.final_vid = trip.offer.batch_vid
        self.source = path.name
        with path.open() as stream:
            for self.line, line in enumerate(stream, 1):
                batch = json.loads(line)
                for rid, old, new in batch["reassigned"]:
                    trip = self.trips.get(rid)
                    self.counts["vehicle_changes"] += 1
                    self.check("reassignment", trip is not None and trip.final_vid == old and old != new
                               and old in self.vehicles and new in self.vehicles and trip.pu is not None
                               and trip.time < batch["time"] <= trip.pu + EPS, (rid, old, new, batch["time"]))
                    if trip:
                        trip.final_vid = new

    def user(self, row):
        rid = _integer(row["request_id"])
        self.counts["users"] += 1
        trip = self.trips.get(rid)
        self.check("unique_users", trip is not None and not trip.user, rid)
        if not trip or trip.user:
            return
        trip.user = True
        self.check("demand_match", (_number(row["rq_time"]), _position(row["start"]), _position(row["end"]),
                   _integer(row["number_passenger"])) == (trip.time, trip.origin, trip.destination, trip.pax), rid)
        q = trip.offer
        if not q:
            return
        chosen = _optional(row["chosen_operator_id"], _integer)
        self.check("decision_match", chosen == (None if q.choice == "no_service" else int(q.choice))
                   and _number(row["decision_time"]) == trip.time, (rid, q.choice, chosen, row["decision_time"]))
        self.check("offer_retained", _same_offer(row["offers"], q), (rid, row["offers"], q))
        if q.choice != "no_service" and "op_min_standard_fare" in self.params:
            price = self.params.get("op_base_fare", 0)
            for key, column in (("op_time_fare", "direct_route_travel_time"),
                                ("op_distance_fare", "direct_route_distance")):
                if self.params.get(key):
                    price += self.params[key] * _number(row[column])
            expected = int(max(price * trip.pax, self.params["op_min_standard_fare"]))
            self.check("static_price", q.fare == expected, (rid, q.fare, expected))
        op = _optional(row["operator_id"], _integer)
        trip.vid, trip.paid = (_optional(row[k], _integer) for k in ("vehicle_id", "fare"))
        trip.pu, trip.do = (_optional(row[k]) for k in ("pickup_time", "dropoff_time"))
        locations = [_optional(row.get(k, ""), _position) for k in ("pickup_location", "dropoff_location")]
        if q.choice != "0":
            self.check("unserved", all(x is None for x in (op, trip.vid, trip.paid, trip.pu, trip.do, *locations)), rid)
            return
        self.check("served", op == 0 and trip.vid in self.vehicles and trip.pu is not None and trip.do is not None
                   and trip.time <= trip.pu < trip.do, (rid, op, trip.vid, trip.pu, trip.do))
        self.check("fare", trip.paid is not None and trip.paid == q.fare, (rid, trip.paid, q.fare))
        self.check("locations", locations[0] in (None, trip.origin) and locations[1] in (None, trip.destination),
                   (rid, locations))
        self.counts["fare_collected"] += trip.paid or 0

    def leg(self, row):
        vid = _integer(row["vehicle_id"])
        start, end = _number(row["start_time"]), _number(row["end_time"])
        origin, dest = _position(row["start_pos"]), _position(row["end_pos"])
        label = (vid, start)
        self.check("vehicle", _integer(row["operator_id"]) == 0 and vid in self.vehicles, label)
        self.check("leg_time", self.start <= start <= end, (vid, start, end))
        if vid in self.last:
            previous, node = self.last[vid]
            self.check("continuity", previous <= start + EPS and node == origin, (vid, previous, start, node, origin))
        self.last[vid] = (end, dest)
        soc = min(_number(row["start_soc"]), _number(row["end_soc"]))
        self.minimum_soc = soc if self.minimum_soc is None else min(self.minimum_soc, soc)
        self.check("soc_not_depleted", soc > 0, (vid, start, soc))
        self.counts["legs"] += 1
        self.counts["distance_m"] += _number(row["driven_distance"])
        kind = row["vehicle_type"].strip()
        if kind not in self.capacities:
            if Path(kind).name != kind or kind not in self.params.get("op_fleet_composition", {kind}):
                raise ValueError(f"Unknown vehicle type {kind!r}")
            with (VEHICLES / f"{kind}.csv").open(newline="", encoding="utf-8-sig") as stream:
                self.capacities[kind] = _integer(dict(csv.reader(stream))["maximum_passengers"])
        seats = self.capacities[kind]
        entering, leaving, reported = (_ids(row[k]) for k in ("rq_boarding", "rq_alighting", "rq_on_board"))
        prior = self.onboard[vid]
        self.check("leg_changes", len(set(entering)) == len(entering) and len(set(leaving)) == len(leaving)
                   and prior.isdisjoint(entering) and prior.issuperset(leaving), (label, entering, leaving, prior))

        # FleetPy reports occupancy after boardings but before removing alighters.
        # Capacity applies on arrival and departure, including party sizes.
        during = prior.union(entering)
        after = during.difference(leaving)
        self.check("manifest", len(reported) == len(during) and set(reported) == during, (label, reported, during))
        load = sum(self.trips[r].pax for r in during if r in self.trips)
        arrival = load - sum(self.trips[r].pax for r in during - prior if r in self.trips)
        departure = load - sum(self.trips[r].pax for r in during - after if r in self.trips)
        self.check("occupancy", _integer(row["occupancy"]) == load, (label, load, row["occupancy"]))
        self.check("capacity", max(arrival, departure) <= seats, (label, arrival, departure, seats))
        self.onboard[vid] = after
        self.counts["peak_passengers"] = max(self.counts["peak_passengers"], arrival, departure)
        self.counts["peak_recorded_occupancy"] = max(self.counts["peak_recorded_occupancy"], load)
        if entering and leaving:
            self.counts["exchanges"] += 1
            self.counts["overlapping_exchanges"] += int(load > seats)
        if entering or leaving:
            self.check("stationary_stop", origin == dest and row["status"].strip() in
                       ("boarding", "boarding_with_charging"), (label, origin, dest))
        for field, riders in (("boarding", entering), ("alighting", leaving)):
            self.counts[field + "s"] += len(riders)
            for rid in riders:
                trip = self.trips.get(rid)
                self.check("booked_event", bool(trip and trip.offer and trip.offer.choice == "0"), (label, rid))
                if not trip:
                    continue
                node, time = (trip.origin, trip.pu) if field == "boarding" else (trip.destination, trip.do)
                self.check(field, trip.vid == vid and node == origin and time is not None and abs(time - start) <= EPS
                           and getattr(trip, field) is None, (label, rid, origin, trip.vid, time, node))
                setattr(trip, field, start)
                if field == "alighting":
                    trip.alighting_end = end

    def reconcile(self, writer):
        writer.writerow(("rid", "raw_time", "time", "start", "end", "pax", *_Offer._fields, "final_vid", "vid", "pu", "do",
                         "paid_fare", "boarding", "alighting", "alighting_end", "actual_wait", "actual_ride",
                         "wait_diff", "ride_diff", "pickup_excess", "ride_excess", "dropoff_excess",
                         "continuous_overrun", "native_overrun", "tail_pickup", "tail_dropoff"))
        samples = {k: array("d") for k in ("actual_wait_s", "actual_ride_s", "wait_error_s", "ride_error_s")}
        self.source = "service.csv"
        for self.line, (rid, trip) in enumerate(self.trips.items(), 2):
            q = trip.offer
            booked = bool(q and q.choice == "0")
            self.check("coverage", q is not None and trip.user, rid)
            self.check("event_pair", (trip.boarding is not None) == (trip.alighting is not None) == booked, rid)
            if trip.final_vid is not None:
                self.check("final_vehicle", trip.final_vid == trip.vid, (rid, trip.final_vid, trip.vid))
            stats = [None] * 11
            if booked and trip.pu is not None and trip.do is not None:
                pu, do = trip.pu, trip.do
                self.counts["served"] += 1
                self.counts["batch_to_actual_changes"] += int(trip.vid != q.batch_vid)
                self.counts["tail_pickups"] += int(pu >= self.end)
                self.counts["tail_dropoffs"] += int(do >= self.end)
                self.counts["tail_alighting_ends"] += int(trip.alighting_end is not None and trip.alighting_end >= self.end)
                if None not in (q.wait, q.ride, *q[8:]):
                    wait, ride = pu - trip.time, do - pu
                    if q.inserted and pu > trip.earliest + self.params["op_max_wait_time"] + EPS:
                        self.counts["inserted_beyond_wait"] += 1
                    delta = (wait, ride, wait - q.wait, ride - q.ride)
                    for values, value in zip(samples.values(), delta):
                        values.append(value)
                    self.counts["different_wait"] += int(abs(delta[2]) > EPS)
                    self.counts["different_ride"] += int(abs(delta[3]) > EPS)
                    excess = (pu - q.latest_pickup, ride - q.max_ride, do - q.latest_dropoff)
                    continuous = max(excess) > EPS or pu < trip.earliest - EPS
                    native = (not math.floor(trip.earliest) - EPS <= pu <= math.ceil(q.latest_pickup) + EPS
                              or do > min(math.ceil(pu + q.max_ride), math.ceil(q.latest_dropoff)) + EPS)
                    for key, value in zip(("continuous_pickup", "continuous_ride", "continuous_dropoff"), excess):
                        self.counts[key] += int(value > EPS)
                    self.counts["continuous_overruns"] += int(continuous)
                    self.counts["native_overruns"] += int(native)
                    self.check("native_bounds", not native, (rid, pu, do, *q[8:]))
                    if continuous and not native:
                        self.violations.writerow(("info", "continuous_only", self.source, self.line, (rid, *excess)))
                    stats = [*delta, *excess, int(continuous), int(native), int(pu >= self.end), int(do >= self.end)]
            writer.writerow((rid, trip.raw, trip.time, trip.origin, trip.destination, trip.pax,
                             *(q or [None] * len(_Offer._fields)), trip.final_vid, trip.vid, trip.pu, trip.do, trip.paid,
                             trip.boarding, trip.alighting, trip.alighting_end, *stats))
        return {key: _distribution(values) for key, values in samples.items()}


def audit_service(case: dict, output: Path) -> dict:
    """Audit the original demand and persisted outputs without re-running FleetPy."""
    standard = output / "standard"
    with (output / "violations.csv").open("w", newline="") as stream:
        issues = csv.writer(stream)
        issues.writerow(("severity", "check", "source", "row", "evidence"))
        audit = _Audit(case, issues)
        audit.read(Path(case["demand_dir"]) / case["params"]["rq_file"], audit.demand)
        audit.read(output / "offers.csv", audit.offer)
        audit.read(standard / "1_user-stats.csv", audit.user)
        if (output / "batches.jsonl").is_file():
            audit.changes(output / "batches.jsonl")
        legs = standard / "2-0_op-stats.csv"
        if legs.exists() or audit.counts["accepted"]:
            audit.read(legs, audit.leg)
        for vid, manifest in audit.onboard.items():
            audit.check("empty_vehicles", not manifest, (vid, manifest))
        with (output / "service.csv").open("w", newline="") as service:
            distributions = audit.reconcile(csv.writer(service))
        counts = audit.counts
        audit.check("request_counts", case["requests"] == counts["requests"] == counts["offers"] == counts["users"]
                    == counts["accepted"] + counts["refusals"] + counts["no_service"], (case["requests"], counts))
        audit.check("service_counts", counts["accepted"] == counts["served"] == counts["boardings"]
                    == counts["alightings"], counts)
    return dict(checks=audit.checks, metrics=dict(counts, minimum_soc=audit.minimum_soc, **distributions),
                findings=audit.findings)
