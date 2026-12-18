"""Reconcile serialized traces from the production pipeline without rerunning the solver."""
from collections import Counter
from itertools import groupby
import math

from src.fleetctrl.planning.PlanRequest import LARGE_INT
from .offers import check_offers
from .service import audit_service

EPS = 1e-8


def _check_pipeline(batch, trace, requests, users, check):
    t = batch["time"]
    sid = f"batch:0:{t}"
    result = batch["result"]
    arrivals = [r["rid"] for r in trace["inputs"] if r["time"] == t]
    decisions = batch["decisions"]
    old = set(batch["old"])
    accepted = [r for r in arrivals if decisions[str(r)] == 0]
    check("snapshot_ids", batch["broker_snapshot"] == result["snapshot_id"] ==
          batch["state"]["snapshot_id"] == batch["verification"]["snapshot_id"] == sid, t)
    check("snapshot_membership", old == set(map(int, batch["state"]["active_plan_requests"]))
          and old.isdisjoint(arrivals), t)
    check("snapshot_detached", batch["snapshot"] == batch["snapshot_after_drain"], t)
    digests, verification = batch["digests"], batch["verification"]
    check("frozen_through_am_entry", set(digests) == {"frozen", "quoted", "decided", "registered", "solver"}
          and len(set(digests.values())) == 1, t)
    expected_digest = digests["frozen"] if trace["verify"] else None
    check("controller_verification", verification["status"] == ("passed" if trace["verify"] else "skipped")
          and verification["fleet_digest"] == verification["am_input_digest"] == expected_digest, t)

    check("decision_set", list(map(int, decisions)) == arrivals and result["admitted"] == accepted, t)
    expected = [["update_sim_state_fleets", t - trace["step"], t], ["update_network", t],
                ["get_new_travelers", t], ["time_trigger", t], ["observe", sid], ["admit", t, sid],
                ["quote", arrivals], ["published", arrivals], ["close_insertion_preview", t, sid]]
    for rid in arrivals:
        row, user = requests[rid], users[rid]
        choice = decisions[str(rid)]
        offer = row["result"]["offer"]
        # The text must be the same at delivery and in the terminal record.
        expected.append(["receive", rid, t, user["offers"]])
        if offer["offered_waiting_time"] is not None:
            expected.append(["choice", rid, t, choice])
            text = (f"0:t_wait:{offer['offered_waiting_time']};t_drive:{offer['offered_driving_time']}"
                    f";fare:{offer['fare']}")
        else:
            text = "0:rejection_reason:no_vehicle_available"
        check("initial_offer_retained", user["offers"] == text, (t, rid))
        check("one_terminal_decision", row["time"] == user["decision_time"] == t
              and row["choice"] == choice == user["chosen_operator_id"] == trace["decisions"][str(rid)]
              and user["fare"] == (offer["fare"] if choice == 0 else None), (t, rid))
    for rid in arrivals:
        if rid in accepted:
            expected.extend([["mark_waiting", rid, 0, t], ["register", rid, t]])
        else:
            expected.append(["finish_unbooked", rid, t, decisions[str(rid)]])
    expected.extend([["admitted", accepted], ["solve"], ["installed"]])
    for entry in result["insertions"]:
        rid = entry["rid"]
        expected.append(["search", rid])
        if entry["retried_without_wait"]:
            expected.append(["search", rid])
        expected.extend([["commit", rid], ["installed"]])
    check("step_and_booking_sequence", expected == batch["calls"], t)
    am = batch["am"]
    check("am_scope", set(am["active"]) == set(am["registered"]) == old | set(accepted)
          and sorted(am["new"]) == sorted(am["unassigned"]) == sorted(accepted)
          and set(accepted) <= set(am["compute"]) & set(am["global_ids"])
          and am["same_objects"] and not am["undecided"]
          and set(am["waiting"]).intersection(arrivals) == set(accepted), t)


def _check_dispatch(batch, requests, bounds, check):
    """Check the queue against native AM, then each successive installed plan."""
    t = batch["time"]
    result, installed = batch["result"], batch["installed"]
    old, admitted = set(batch["old"]), set(result["admitted"])
    am = set(map(int, result["am_assignments"]))
    queue = sorted(admitted - am, key=lambda rid: (requests[rid]["trial"]["rq_time"], rid))
    check("dispatch_sets", old <= am <= old | admitted and installed[0]["assignments"] == result["am_assignments"]
          and installed[-1]["assignments"] == result["assignments"]
          and set(map(int, result["assignments"])) == old | admitted, t)
    groups = [(rid, list(group)) for rid, group in groupby(batch["searches"], key=lambda row: row["rid"])]
    check("insertion_queue", len(installed) == 1 + len(queue) and [rid for rid, _ in groups] == queue
          and all([x["rid"] for x in group] == queue for group in (batch["commits"], result["insertions"])), t)
    searches = dict(groups)
    for rid in admitted:
        trial = requests[rid]["trial"]
        bounds[str(rid)] = [trial["t_pu_latest"], trial["max_trip_time"], trial["t_do_latest"]]
    for index, state in enumerate(installed):
        check("joint_stop_sequence", state["stops"] == state["routes"], (t, index))
        check("installed_scope", set(map(int, state["assignments"])) == am.union(queue[:index])
              and state["times"].keys() == state["assignments"].keys(), (t, index))
        if index:
            k = index - 1
            prev = installed[k]
            commit = batch["commits"][k]
            item = result["insertions"][k]
            key = str(item["rid"])
            vid = item["vid"]
            attempts = searches.get(item["rid"], [])
            check("search_uses_latest_plan", bool(attempts) and all(a["plans"] == prev for a in attempts), (t, key))
            # Flow fixtures use waiting:unlimited without passenger-specific limits.
            latest, ride, _ = bounds[key]
            expected = [bounds[key]]
            if item["retried_without_wait"]:
                expected.append([LARGE_INT, ride, LARGE_INT + ride])
            pu = state["times"][key][0]
            level = "unlimited_wait" if len(attempts) == 2 else "original"
            check("only_wait_relaxed", item.get("search_level") == level and [a["trial"] for a in attempts] == expected
                  and [a.get("found") for a in attempts] == [False] * (len(expected) - 1) + [True]
                  and pu <= math.ceil(expected[-1][0]) + EPS, (t, key))
            deadline = max(latest, pu)
            check("external_commit", commit["external"] and commit["rebuild"] and commit["shared"]
                  and vid == state["assignments"][key] == commit["vid"]
                  and all(state["assignments"][r] == v for r, v in prev["assignments"].items())
                  and item["pickup_deadline"] == deadline, (t, key))
            bounds[key] = [deadline, ride, deadline + ride]
        check("commitment_stable", state["bounds"] == {str(r): bounds[str(r)] for r in old | admitted}, (t, index))
        for rid, pair in state["times"].items():
            pu, do = pair
            latest, ride, latest_do = bounds[rid]
            check("native_planned_bounds", pu <= math.ceil(latest) + EPS and
                  do <= min(math.ceil(pu + ride), math.ceil(latest_do)) + EPS, (t, index, rid))


def audit_flow(name, trace):
    checks = dict(no_remaining=not any(trace["remaining"].values()))
    metrics = dict(users=len(trace["users"]), legs=len(trace["legs"]))
    findings = []

    def check(key, passed, context):
        if not passed and checks.get(key, True):
            findings.append(f"First mismatch for {key} at {context}.")
        checks[key] = checks.get(key, True) and bool(passed)

    start, end, step = trace["ticks"][0], trace["ticks"][-1] + trace["step"], trace["step"]
    expected = [dict(rid=int(r["request_id"]), time=int(r["rq_time"]) // step * step,
                     origin=int(r["start"]), destination=int(r["end"]), pax=int(r.get("number_passenger", 1)))
                for r in trace["raw"] if start <= int(r["rq_time"]) < end and r["start"] != r["end"]]
    check("csv_to_demand", sorted(expected, key=lambda x: x["time"]) == trace["inputs"], "raw demand")
    if name == "example_control":
        checks["complete_control"] = len(trace["inputs"]) == metrics["users"] == 100 and metrics["legs"] > 0
        return dict(checks=checks, metrics=metrics, findings=findings)

    service = audit_service(trace)
    checks.update(service["checks"])
    metrics.update(service["metrics"])
    findings.extend(service["findings"])
    checks.update(check_offers(trace["offer"]))
    rows = trace["offer"]["requests"]
    requests = {row["rid"]: row for row in rows}
    users = {int(row["request_id"]): row for row in trace["users"]}
    batches = trace["batches"]
    check("all_steps", [b["time"] for b in batches] == trace["ticks"]
          == [b["time"] for b in trace["offer"]["batches"]], "clock")
    check("no_tail_booking", all(event[0] in ("update_sim_state_fleets", "update_network")
                                 for event in trace["outside"]), "drain")
    check("every_input_quoted_once", Counter(r["rid"] for r in rows) ==
          Counter(r["rid"] for r in trace["inputs"]), "arrivals")
    bounds = {}
    for batch in batches:
        _check_pipeline(batch, trace, requests, users, check)
        _check_dispatch(batch, requests, bounds, check)

    losses = []
    deviations = []
    for rid, (latest, ride, latest_do) in bounds.items():
        user, row = users[int(rid)], requests[int(rid)]
        pu, do = user["pickup_time"], user["dropoff_time"]
        quoted = row["result"]["offer"]
        wait_diff = pu - row["trial"]["rq_time"] - quoted["offered_waiting_time"]
        ride_diff = do - pu - quoted["offered_driving_time"]
        deviations.append([int(rid), wait_diff, ride_diff])
        check("native_actual_bounds", math.floor(row["trial"]["t_pu_earliest"]) - EPS <= pu <= math.ceil(latest) + EPS
              and do <= min(math.ceil(pu + ride), math.ceil(latest_do)) + EPS, rid)
        if max(pu - latest, do - pu - ride, do - latest_do) > EPS:
            losses.append(dict(rid=rid, pickup=pu - latest, ride=do - pu - ride, dropoff=do - latest_do))
    check("continuous_actual_bounds", not losses, losses[:1])
    choices = Counter(trace["decisions"].values())
    inserted = [e["rid"] for b in batches for e in b["result"]["insertions"]]
    metrics.update(steps=len(batches), empty_steps=sum(not b["decisions"] for b in batches),
                   previous_commitments=sum(bool(b["old"]) for b in batches),
                   previews=len(rows), candidates=sum(len(r["candidates"]) for r in rows),
                   previews_with_old=sum(len(b["decisions"]) for b in batches if b["old"]),
                   preview_to_batch_vehicle_changes=sum(
                       requests[r]["winner"]["vid"] != b["result"]["assignments"][str(r)]
                       for b in batches for r in b["result"]["admitted"]),
                   tied_requests=sum(r["winner"] is not None and
                                     sum(c["delta"] == r["winner"]["delta"] for c in r["candidates"]) > 1
                                     for r in rows), choices=choices[0] + choices[-1],
                   accepted=choices[0], refusals=choices[-1], no_service=choices[None],
                   am_new=choices[0] - len(inserted), insertions=inserted,
                   different_wait=sum(abs(x[1]) > EPS for x in deviations),
                   different_ride=sum(abs(x[2]) > EPS for x in deviations),
                   largest_extra_wait=max(deviations, key=lambda x: x[1], default=None),
                   continuous_overruns=losses)
    if name in ("mixed", "mixed_reverse"):
        check("old_rider_and_three_decisions", trace["decisions"] ==
              {"1": 0, "2": 0, "3": -1, "4": None, "5": 0}
              and batches[1]["old"] == [5] and len(inserted) == 1, name)
    elif name.startswith("order_"):
        check("independent_pressure", choices == Counter({0: 3, None: 1}) and len(inserted) == 2
              and all(requests[r]["result"]["offer"]["offered_waiting_time"] == 0 for r in (1, 2, 3))
              and metrics["largest_extra_wait"][1] > 900, name)
    elif name == "shared":
        check("exchange_at_capacity", metrics["service_exchanges"] > 0
              and metrics["service_peak_pax"] == trace["capacity"]["0"], name)
    elif name.startswith("example"):
        check("example_coverage", len(rows) == 100 and len(batches) == 120
              and choices[None] > 0 and not choices[-1] and bool(inserted), name)
    return dict(checks=checks, metrics=metrics, findings=findings)
