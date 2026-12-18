"""Reconcile completed service using only the captured JSON records."""

from collections import Counter, defaultdict
from math import isclose, isfinite


EVENTS = ("record_boarding", "record_alighting_start", "user_ends_alighting")


def _ids(leg, field):
    return [int(value) for value in leg[field].split(";") if value]


def _node(position, node):
    return position == f"{node};-1;-1"


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def audit_service(trace):
    """Compare each rider's event sequence with vehicle legs in execution order."""
    checks, metrics, findings = {}, {}, []

    def check(key, passed, context):
        key = "service_" + key
        if not passed and checks.get(key, True):
            findings.append(f"{key} failed at {context}.")
        checks[key] = checks.get(key, True) and bool(passed)

    inputs = {r["rid"]: r for r in trace["inputs"]}
    choices = {int(rid): choice for rid, choice in trace["decisions"].items()}
    capacity = {int(vid): size for vid, size in trace["capacity"].items()}
    start_soc = {vid: soc for vid, _, _, soc in trace.get("initial", [])}
    users = trace["users"]
    booked = {rid for rid, choice in choices.items() if type(choice) is int and choice == 0}
    check("unique_inputs", len(inputs) == len(trace["inputs"]), "input IDs")
    check("decisions", choices.keys() == inputs.keys() and len(choices) == len(trace["decisions"])
          and all(v is None or (type(v) is int and v in (-1, 0)) for v in choices.values()), "booking decisions")
    check("one_user_per_input", Counter(int(u["request_id"]) for u in users) == Counter(inputs.keys()), "user IDs")
    check("party_sizes", all(type(r["pax"]) is int and r["pax"] > 0 for r in inputs.values()), "input party sizes")

    # FleetPy handles all boardings before alightings within one update.
    # Only each passenger's callback order is chronological across vehicles.
    events, stops = defaultdict(list), defaultdict(list)
    for action, rid, vid, op, t in trace["events"]:
        events[rid].append((action, vid, op, t))
    check("event_ids", events.keys() == booked, "passenger callbacks")
    for row in users:
        rid = int(row["request_id"])
        rq = inputs.get(rid)
        if rq is None:
            continue
        check("request", row["rq_time"] == rq["time"] and row["number_passenger"] == rq["pax"]
              and _node(row["start"], rq["origin"]) and _node(row["end"], rq["destination"]), f"request {rid}")
        pu, do = row["pickup_time"], row["dropoff_time"]
        vid, op = row["vehicle_id"], row["operator_id"]
        if rid not in booked:
            check("unserved", all(v is None for v in (pu, do, vid, op)) and rid not in events
                  and not row["pickup_location"] and not row["dropoff_location"], f"unbooked request {rid}")
            continue
        check("actual_trip", op == 0 and vid in capacity and _number(pu) and _number(do)
              and rq["time"] <= pu < do, f"request {rid}")
        check("user_locations", _node(row["pickup_location"] or row["start"], rq["origin"])
              and _node(row["dropoff_location"] or row["end"], rq["destination"]), f"request {rid}")
        sequence = events.get(rid, [])
        check("callbacks", tuple(e[0] for e in sequence) == EVENTS
              and all((v, o) == (vid, op) and _number(t) for _, v, o, t in sequence)
              and (sequence[0][3], sequence[1][3]) == (pu, do) and sequence[1][3] <= sequence[2][3],
              f"request {rid}")

    def load(riders):
        return sum(inputs[rid]["pax"] for rid in riders if rid in inputs)

    onboard, previous = defaultdict(set), {}
    exchanges = peak = recorded_peak = overlaps = 0
    for index, leg in enumerate(trace["legs"]):
        vid, op = leg["vehicle_id"], leg["operator_id"]
        start, end = leg["start_time"], leg["end_time"]
        here = f"vehicle {vid}, leg {index}, time {start}"
        check("vehicle", op == 0 and vid in capacity, here)
        check("leg_times", _number(start) and _number(end) and start <= end, here)
        initial, final = leg["start_soc"], leg["end_soc"]
        check("soc", _number(initial) and _number(final) and 0 <= initial <= 1 and 0 <= final <= 1
              and (final <= initial or (leg.get("charging_power") or 0) > 0), here)
        if vid not in previous and vid in start_soc:
            check("initial_soc", initial == start_soc[vid], here)
        if vid in previous:
            last = previous[vid]
            check("continuous_soc", _number(initial) and _number(last["end_soc"])
                  and isclose(last["end_soc"], initial, rel_tol=0, abs_tol=1e-12), here)
            check("continuous_route", last["end_pos"] == leg["start_pos"] and _number(last["end_time"])
                  and _number(start) and last["end_time"] <= start + 1e-8, here)
        previous[vid] = leg

        entering, leaving, recorded = (_ids(leg, k) for k in ("rq_boarding", "rq_alighting", "rq_on_board"))
        prior = onboard[vid]
        check("passenger_changes", len(set(entering)) == len(entering) and len(set(leaving)) == len(leaving)
              and prior.isdisjoint(entering) and set(leaving) <= prior, here)
        # Vehicles append boarding passengers at the start of the stop and
        # record occupancy before removing passengers at the end of the stop.
        during = prior.union(entering)
        after = during.difference(leaving)
        check("manifest", during <= booked and Counter(recorded) == Counter(during), here)
        check("occupancy", leg["occupancy"] == load(during), here)
        seats = capacity.get(vid, 0)
        check("capacity", max(load(prior), load(after)) <= seats, here)
        exchanges += int(bool(entering and leaving))
        overlaps += int(load(during) > seats and bool(entering and leaving))
        peak, recorded_peak = max(peak, load(after)), max(recorded_peak, leg["occupancy"])
        onboard[vid] = after
        for riders, field in ((entering, "origin"), (leaving, "destination")):
            for rid in riders:
                check("stop_locations", rid in inputs and _node(leg["start_pos"], inputs[rid][field])
                      and leg["start_pos"] == leg["end_pos"] and leg["status"] in ("boarding", "boarding_with_charging"),
                      f"{here}, request {rid}")
                if field == "origin":
                    stops[rid].append((EVENTS[0], vid, op, start))
                else:
                    stops[rid].extend(((EVENTS[1], vid, op, start), (EVENTS[2], vid, op, end)))

    check("legs_match_events", stops.keys() == booked and stops == events, "boarding and alighting legs")
    check("empty_vehicles", not any(onboard.values()), "final manifests")
    metrics.update(service_bookings=len(booked), service_events=len(trace["events"]), service_legs=len(trace["legs"]),
                   service_exchanges=exchanges, service_peak_pax=peak, service_peak_occupancy=recorded_peak,
                   service_overlapping_exchanges=overlaps)
    return dict(checks=checks, metrics=metrics, findings=findings)
