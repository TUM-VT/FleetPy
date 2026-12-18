"""Exercise passenger bookkeeping, the native drain and invalid admission inputs."""

from contextlib import ExitStack
from copy import copy
import csv
from pathlib import Path
from unittest.mock import patch

from src.demand.demand import BUFFER_SIZE
from .fixtures import make_sim


CASES = ("lifecycle_cutoff", "lifecycle_midnight", "lifecycle_duplicates",
         "lifecycle_long", "lifecycle_stall", "lifecycle_faults", "lifecycle_options")


def _read(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _source(folder, rows):
    path = folder / "requests.csv"
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rq_time", "start", "end", "request_id"))
        writer.writerows(rows)
    return path


def _remaining(sim):
    d, op = sim.demand, sim.operators[0]
    return dict(future=sum(map(len, d.future_requests.values())), active=sorted(d.rq_db),
                waiting=sorted(d.waiting_rq), undecided=sorted(d.undecided_rq), controller=sorted(op.rq_dict),
                assigned=sorted(op.rid_to_assigned_vid), am=sorted(op.RPBO_Module.active_requests),
                passengers=sum(len(v.pax) for v in op.sim_vehicles),
                legs=sum(len(v.assigned_route) for v in op.sim_vehicles))


def _drive(name, folder):
    """Run the standard entry, including CSV output, the final flush and evaluation."""
    start, end, step, boarding = 0, 60, 60, 30
    rows = [(0, 0, 3, 1)]
    if name == "lifecycle_cutoff":
        # A 90 s stop puts drop-off near t=350 and alighting completion near
        # t=440. Flush one buffer of rejections, then a second including ID 1.
        end, step, boarding = 390, 30, 90
        rows += [(0, 6, 3, 2 + i) for i in range(BUFFER_SIZE)]
        rows += [(330, 6, 3, 2 + BUFFER_SIZE + i) for i in range(BUFFER_SIZE - 1)]
    elif name == "lifecycle_midnight":
        start, end = 86280, 86400
        rows = [(86279, 0, 3, 2), (86280, 6, 3, 3), (86339, 6, 3, 4), (86340, 6, 3, 5),
                (86341, 6, 3, 6), (86399, 0, 3, 1), (86400, 0, 3, 7), (86399, 0, 0, 8)]
    source = _source(folder, rows)
    output = folder / "standard"
    sim = make_sim(source, start=start, end=end, step=step, output=output,
                   op_const_boarding_time=boarding, op_max_wait_time=5)
    if name == "lifecycle_long":
        # One real, steadily progressing trip takes more than the native four-hour limit.
        sim.routing_engine._current_tt_factor = 60.0
    users = output / "1_user-stats.csv"
    op = sim.operators[0]
    advance, drain = sim.update_sim_state_fleets, sim.record_remaining_assignments
    tail, flushes, before = [], [], {}

    def update(previous, t):
        if t > end + 6 * 3600:
            raise TimeoutError("Lifecycle probe exceeded six hours of tail updates")
        if name != "lifecycle_stall" or t < end:
            advance(previous, t)
        if t >= end:
            vehicle = op.sim_vehicles[0]
            tail.append([t, str(vehicle.pos), len(vehicle.assigned_route)])
        elif users.exists():
            count = len(_read(users))
            if not flushes or count != flushes[-1]:
                flushes.append(count)

    def finish():
        before.update(ids=[int(u["request_id"]) for u in _read(users)], remaining=_remaining(sim))
        drain()

    error = None
    with ExitStack() as stack:
        stack.enter_context(patch.object(sim, "update_sim_state_fleets", update))
        stack.enter_context(patch.object(sim, "record_remaining_assignments", finish))
        calls = {key: stack.enter_context(patch.object(obj, key, wraps=getattr(obj, key)))
                 for obj, key in ((sim.broker, "admit_batch"), (op.RPBO_Module, "compute_new_vehicle_assignments"),
                                  (sim.demand, "record_remaining_users"), (sim, "evaluate"))}
        try:
            sim.run()
        except RuntimeError as exc:
            if "Unfinished passenger requests" not in str(exc):
                raise
            error = str(exc)
    return dict(source=_read(source), start=start, end=end, step=step, before=before, flushes=flushes,
                tail=tail, error=error, remaining=_remaining(sim), calls={k: m.call_count for k, m in calls.items()},
                users=_read(users), legs=_read(output / "2-0_op-stats.csv"), final=_read(output / "final_state.csv"),
                evaluated=(output / "standard_eval.csv").is_file(), buffered=len(sim.demand.user_stat_buffer))


def _duplicates(folder):
    """Read the input independently of Demand's ID-keyed dictionaries."""
    result = {}
    for kind, first, second in (("same_batch", 6, 1), ("active", 0, 60), ("after_rejection", 6, 60)):
        sub = folder / kind
        sub.mkdir()
        source = _source(sub, [(0, first, 3, 1), (second, 0, 3, 1)])
        sim = make_sim(source)
        loaded = [[int(t), rid, int(r.o_pos[0])] for t, group in sim.demand.future_requests.items()
                  for rid, r in group.items()]
        error = None
        try:
            sim.run()
        except (ValueError, RuntimeError) as exc:
            error = str(exc)
        result[kind] = dict(raw=_read(source), loaded=loaded, error=error,
                            recorded=[int(row["request_id"]) for row in sim.demand.user_stat_buffer])
    return result


def _fault(kind):
    """Inject one fault into a fresh real batch, after a valid first result where possible."""
    sim = make_sim()
    op, broker = sim.operators[0], sim.broker
    module, requests = broker.offer_module, sim.demand.future_requests[0]
    admit, collect, preview = broker.admit_batch, module.collect_offers, op.preview_insertion

    def stale(t, arrivals, state):
        state = copy(state)
        state.snapshot_id = "batch:0:60"
        return admit(t, arrivals, state)

    def broken_preview(t, sid, trial):
        if trial.get_rid_struct() == 2:
            raise RuntimeError("Injected preview failure")
        return preview(t, sid, trial)

    def corrupt():
        results = collect()
        if kind == "missing":
            results.pop()
        elif kind == "duplicate":
            results.append(results[1])
        elif kind == "stale_offer":
            results[1].snapshot_id = "batch:0:60"
        elif kind == "negative_fare":
            results[1].offer.fare = -1
        return results

    choices = {"undecided": None, "boolean": False, "foreign_operator": 2}
    error = None
    with ExitStack() as stack:
        if kind in choices:
            fault = patch.object(requests[2], "choose_offer", return_value=choices[kind])
        elif kind == "stale_snapshot":
            fault = patch.object(broker, "admit_batch", stale)
        elif kind == "preview":
            fault = patch.object(op, "preview_insertion", broken_preview)
        else:
            fault = patch.object(module, "collect_offers", corrupt)
        stack.enter_context(fault)
        am = op.RPBO_Module
        solve = stack.enter_context(patch.object(am, "compute_new_vehicle_assignments",
                                                 wraps=am.compute_new_vehicle_assignments))
        try:
            sim.step(0)
        except (ValueError, RuntimeError) as exc:
            error = str(exc)
    return dict(error=error, solved=solve.call_count, delivered=[rid for rid, rq in requests.items() if rq.offer],
                remaining=_remaining(sim), recorded=len(sim.demand.user_stat_buffer),
                published=op.last_batch is not None or broker.last_snapshot_id is not None)


FAULTS = {"stale_snapshot": "Unexpected admission snapshot", "preview": "Injected preview failure",
          "missing": "Missing initial offers", "duplicate": "duplicate initial offer",
          "stale_offer": "does not match", "negative_fare": "Invalid initial offer",
          "undecided": "choice None", "boolean": "choice False", "foreign_operator": "choice 2"}


def _option_probe(options):
    """Observe optional base-controller policies at the immediate booking boundary."""
    sim = make_sim([(0, 0, 3, 1)], **options)
    ctrl = sim.operators[0]
    request = sim.demand.future_requests[0][1]
    error = None
    am = ctrl.RPBO_Module
    with patch.object(am, "compute_new_vehicle_assignments", wraps=am.compute_new_vehicle_assignments) as solve:
        try:
            sim.step(0)
        except RuntimeError as exc:
            if "Invalid immediate request" not in str(exc):
                raise
            error = str(exc)
    formal = ctrl.rq_dict.get(1)
    offer = request.return_offer(0)
    operational = formal.get_current_offer() if formal is not None else None
    return dict(options=options, error=error, calls=solve.call_count, delivered=offer.to_output_str(),
                decision=request.get_chosen_operator(), waiting=list(sim.demand.waiting_rq),
                distance=request.direct_route_travel_distance,
                reservation=formal.get_reservation_flag() if formal is not None else None,
                rejection=operational.to_output_str() if operational is not None else None,
                registered=list(ctrl.rq_dict), active=list(am.active_requests),
                batch=ctrl.last_batch is not None)


def simulate(name, folder: Path):
    if name == "lifecycle_options":
        return {key: _option_probe(options) for key, options in (
            ("control", {}), ("distance", dict(op_min_rq_distance=3000)),
            ("horizon", dict(op_min_wait_time=60, op_short_term_horizon=30)))}
    if name == "lifecycle_faults":
        return {kind: _fault(kind) for kind in FAULTS}
    if name == "lifecycle_duplicates":
        return _duplicates(folder)
    if name not in CASES:
        raise ValueError(name)
    return _drive(name, folder)


def _check_files(name, trace, checks, metrics):
    """Derive arrivals from the raw CSV, before any ID-keyed dictionaries."""
    start, end, step = trace["start"], trace["end"], trace["step"]
    expected = sorted((int(row["request_id"]), int(row["rq_time"]) // step * step)
                      for row in trace["source"] if start <= int(row["rq_time"]) < end and row["start"] != row["end"])
    users = trace["users"]
    actual = sorted((int(row["request_id"]), float(row["rq_time"])) for row in users)
    booked = [row for row in users if row["chosen_operator_id"]]
    rejected = [row for row in users if not row["chosen_operator_id"]]
    checks.update(filtered_arrivals_once=actual == expected,
                  immediate_decisions=all(float(r["decision_time"]) == float(r["rq_time"]) for r in users),
                  one_booking=[r["request_id"] for r in booked] == ["1"],
                  rejection_records=all(r["offers"] == "0:rejection_reason:no_vehicle_available"
                                        and not any(r[k] for k in ("operator_id", "vehicle_id", "fare",
                                                                    "pickup_time", "dropoff_time")) for r in rejected),
                  flushed=not trace["buffered"] and bool(trace["final"]) and trace["evaluated"],
                  finished=not any(trace["remaining"].values()) and trace["error"] is None)
    metrics.update(raw=len(trace["source"]), eligible=len(expected), written=len(actual), rejected=len(rejected))
    for action, field in (("rq_boarding", "pickup_time"), ("rq_alighting", "dropoff_time")):
        events = [(rid, float(leg["vehicle_id"]), float(leg["start_time"]))
                  for leg in trace["legs"] for rid in leg[action].split(";") if rid]
        checks[action] = events == [(r["request_id"], float(r["vehicle_id"]), float(r[field])) for r in booked]
    alighting = [leg for leg in trace["legs"] if leg["rq_alighting"] == "1"]
    checks["alighting_record"] = len(alighting) == 1
    if alighting:
        metrics.update(dropoff_s=float(alighting[0]["start_time"]), alighting_end_s=float(alighting[0]["end_time"]))
    before = trace["before"]
    if name == "lifecycle_cutoff":
        checks["crossing"] = metrics.get("dropoff_s", end) < end < metrics.get("alighting_end_s", 0)
        checks["recorded_while_active"] = (before["ids"].count(1) == 1 and before["remaining"]["active"] == [1]
                                           and before["remaining"]["controller"] == [1])
        checks["two_disk_flushes"] = trace["flushes"] == [BUFFER_SIZE] and len(before["ids"]) == 2 * BUFFER_SIZE
    else:
        checks["last_batch"] = (len(booked) == 1 and float(booked[0]["rq_time"]) == end - step
                                and 1 not in before["ids"] and before["remaining"]["waiting"] == [1])
        checks["absolute_midnight"] = metrics.get("dropoff_s", 0) > 86400


def analyze(name, trace: dict):
    """Separate observation of expected errors from outstanding lifecycle risks."""
    checks, metrics, findings = {}, {}, []
    if name == "lifecycle_options":
        checks["default_booking"] = trace["control"]["calls"] == 1 and trace["control"]["batch"]
        for key in ("distance", "horizon"):
            row = trace[key]
            checks[key + "_no_late_abort"] = not (row["error"] and row["decision"] == 0)
            checks[key + "_abort_stops_am"] = not row["error"] or (not row["batch"] and not row["calls"])
            if not checks[key + "_no_late_abort"]:
                findings.append(f"Non-default {key} configuration aborted after acceptance: {row['error']}")
    elif name == "lifecycle_faults":
        for kind, expected in FAULTS.items():
            trial = trace[kind]
            remaining = trial["remaining"]
            checks[kind + "_caught"] = expected in (trial["error"] or "")
            choices = kind in ("undecided", "boolean", "foreign_operator")
            checks[kind + "_isolated"] = (trial["delivered"] == ([1, 2] if choices else [])
                                          and not trial["solved"] and not trial["recorded"] and not trial["published"]
                                          and remaining["active"] == remaining["undecided"] == [1, 2, 3, 4]
                                          and not any(v for k, v in remaining.items() if k not in ("active", "undecided")))
        metrics["faults"] = len(trace)
    elif name == "lifecycle_duplicates":
        for kind, trial in trace.items():
            ids = [row["request_id"] for row in trial["raw"]]
            checks[kind + "_injected"] = ids == ["1", "1"]
            checks[kind + "_blocked"] = "duplicate" in (trial["error"] or "").lower()
            metrics[kind + "_loaded"] = len(trial["loaded"])
            metrics[kind + "_written"] = len(trial["recorded"])
        if trace["same_batch"]["loaded"] == [[0, 1, 0]]:
            findings.append("Demand silently overwrote an ID shared by two rows in the same time step.")
        if trace["after_rejection"]["recorded"] == [1, 1]:
            findings.append("An ID reused after a rejection produced multiple terminal records.")
    else:
        calls, tail, end = trace["calls"], trace["tail"], trace["end"]
        batches = (end - trace["start"]) // trace["step"]
        checks["no_tail_decisions"] = calls["admit_batch"] == calls["compute_new_vehicle_assignments"] == batches
        checks["tail_clock"] = bool(tail) and all(t == end + i * trace["step"] for i, (t, _, _) in enumerate(tail))
        metrics.update(batches=batches, tail_updates=len(tail))
        if name in ("lifecycle_long", "lifecycle_stall"):
            moved = len({pos for _, pos, _ in tail}) > 1
            metrics["positions"] = len({pos for _, pos, _ in tail})
            metrics["tail_seconds_after_cutoff"] = tail[-1][0] - end if tail else None
            checks["motion_observed_as_injected"] = moved == (name == "lifecycle_long")
            checks["native_limit"] = metrics["tail_seconds_after_cutoff"] == 4 * 3600
            checks["unfinished_reported"] = ("{1}" in (trace["error"] or "")
                                             and trace["remaining"]["controller"] == [1])
            checks["no_normal_completion"] = (not calls["record_remaining_users"] and not calls["evaluate"]
                                              and not trace["users"] and not trace["evaluated"])
            if name == "lifecycle_long":
                checks["moving_trip_completed"] = not trace["remaining"]["active"] and not trace["error"]
                if moved and checks["native_limit"] and not checks["moving_trip_completed"]:
                    findings.append("The four-hour cutoff stopped a moving vehicle before its passenger arrived.")
            else:
                checks["stall_detected_before_limit"] = bool(trace["error"]) and not checks["native_limit"]
                if not moved and checks["native_limit"]:
                    findings.append("A stationary, unserved booking reached the native time limit without a stall diagnosis.")
        else:
            _check_files(name, trace, checks, metrics)
    return dict(checks=checks, metrics=metrics, findings=findings)
