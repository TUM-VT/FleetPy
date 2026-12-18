"""Inject one post-admission fault per simulation and guard the AM entry point."""
from copy import copy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from src.misc.globals import VRL_STATES

from .fixtures import make_sim


CASES = ("freeze_faults",)

# Only full verification promises to detect changes inside an existing plan.
_FULL = {
    "nested_snapshot": "callback.vehicle_plans[0].list_plan_stops",
    "vehicle": "fleet.vehicles[vid=0].soc",
    "plan": "fleet.vehicle_plans[0].list_plan_stops",
    "old_request": "fleet.active_plan_requests[1].t_pu_latest",
    "assignment": "AM['current_assignments']",
    "lock": "AM['r2v_locked']",
    "rebuild": "AM['rebuild_rtv']",
}
_CORE = ("missing", "extra", "duplicate", "old_clone", "new_clone", "stale_id")


class _BlockedSolve(Exception):
    """Raised by the probe itself if a fault reaches the solver."""


def _inject(fault, ctrl, state, accepted):
    am = ctrl.RPBO_Module
    if fault == "nested_snapshot":
        state.vehicle_plans[0].list_plan_stops[-1].boarding_dict[-1].append(99)
    elif fault == "vehicle":
        ctrl.sim_vehicles[0].soc -= 0.1
    elif fault == "plan":
        ctrl.veh_plans[0].list_plan_stops[-1].max_trip_time_dict[1] += 1
    elif fault == "old_request":
        ctrl.rq_dict[1].t_pu_latest += 1
    elif fault == "assignment":
        am.current_assignments.pop(0)
    elif fault == "lock":
        am.r2v_locked.pop(1)
    elif fault == "rebuild":
        if 0 in am.rebuild_rtv:
            del am.rebuild_rtv[0]
        else:
            am.rebuild_rtv[0] = 1
    elif fault == "missing":
        del am.active_requests[2]
    elif fault == "extra":
        am.unassigned_requests[99] = 1
    elif fault == "duplicate":
        return accepted + accepted
    elif fault in ("old_clone", "new_clone"):
        rid = 1 if fault == "old_clone" else 2
        am.active_requests[rid] = copy(ctrl.rq_dict[rid])
    elif fault == "stale_id":
        state.snapshot_id = "batch:0:0"
    elif fault != "clean":
        raise ValueError(fault)
    return accepted


def _probe(verify, fault):
    # At t=60 rider 1 has finished boarding. The second pickup fits after
    # the return trip. Let the actual broker book it before changing anything.
    sim = make_sim([(0, 0, 3, 1), (60, 0, 3, 2)], verify=verify, op_max_wait_time=900)
    sim.step(0)
    ctrl = sim.operators[0]
    am = ctrl.RPBO_Module
    book = sim.broker.admit_batch
    compute = am.compute_new_vehicle_assignments
    row = dict(fault=fault, verify=verify, calls=0, error=None, message=None)

    def admit(t, arrivals, state):
        accepted = book(t, arrivals, state)
        row.update(snapshot=state.snapshot_id, status=state.vehicles[0].status,
                   old=list(state.active_plan_requests), stops=len(state.vehicle_plans[0].list_plan_stops),
                   lock=am.r2v_locked.get(1), accepted=list(accepted), active=sorted(am.active_requests),
                   waiting=sorted(sim.demand.waiting_rq), unassigned=sorted(am.unassigned_requests))
        return _inject(fault, ctrl, state, accepted)

    def guard(*args, **kwargs):
        row["calls"] += 1
        if fault != "clean":
            raise _BlockedSolve("Invalid input reached AM. The probe prevented execution.")
        return compute(*args, **kwargs)

    with patch.object(sim.broker, "admit_batch", admit), patch.object(am, "compute_new_vehicle_assignments", guard):
        try:
            sim.step(60)
        except (RuntimeError, _BlockedSolve) as exc:
            row.update(error=type(exc).__name__, message=str(exc))
    row["batch"] = ctrl.last_batch.snapshot_id if ctrl.last_batch else None
    row["check"] = asdict(ctrl.last_fleet_check) if ctrl.last_fleet_check else None
    return row


def simulate(name, folder: Path):
    if name not in CASES:
        raise ValueError(name)
    return {"probes": [_probe(verify, fault) for verify in (True, False)
                       for fault in ("clean", *_CORE, *(_FULL if verify else ()))]}


def _expected(row):
    fault, verify = row["fault"], row["verify"]
    if fault == "clean":
        check = row["check"] or {}
        a, b = check.get("fleet_digest"), check.get("am_input_digest")
        return (row["calls"] == 1 and row["error"] is None and row["batch"] == "batch:0:60"
                and check.get("snapshot_id") == row["batch"]
                and check.get("status") == ("passed" if verify else "skipped")
                and (bool(a) and a == b if verify else a is None and b is None))
    if row["calls"] or row["batch"] is not None or row["check"] is not None:
        return False
    if fault in ("missing", "extra", "duplicate"):
        return row["error"] == "RuntimeError" and "Admission mismatch at 60" in row["message"]
    if not verify:
        return row["error"] == "RuntimeError" and "Invalid admission context for batch:0:60" in row["message"]
    fields = dict(_FULL, old_clone="AM.active_requests[1]", new_clone="AM.active_requests[2]",
                  stale_id="callback.snapshot_id")
    return (row["error"] == "FleetStateConsistencyError" and "batch:0:60" in row["message"]
            and fields[fault] in row["message"])


def analyze(name, trace: dict):
    probes = trace["probes"]
    checks, findings = {}, []
    for row in probes:
        key = ("verified_" if row["verify"] else "unchecked_") + row["fault"]
        ready = (row.get("snapshot") == "batch:0:60" and row["status"] == VRL_STATES.ROUTE.value
                 and row["old"] == [1] and row["stops"] > 0 and row["lock"] == 0
                 and row["active"] == [1, 2] and row["accepted"] == row["waiting"] == row["unassigned"] == [2])
        checks[key] = ready and _expected(row)
        if not checks[key]:
            findings.append(f"{key}: ready={ready}, AM entry count={row['calls']}, error={row['message']!r}.")
    checks["complete_matrix"] = len(checks) == len(probes) == 2 * (1 + len(_CORE)) + len(_FULL)
    faults = [p for p in probes if p["fault"] != "clean"]
    metrics = dict(probes=len(probes), faults=len(faults), unexpected_am_entries=sum(p["calls"] for p in faults))
    return dict(checks=checks, metrics=metrics, findings=findings)
