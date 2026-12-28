"""Passenger and operator metrics for completed Manhattan OFF/ON collections."""

import json
import math
from pathlib import Path

import numpy as np

from src.misc import globals as G
from studies.decoupled_offer.collection.run_checks import _rows
from studies.decoupled_offer.manhattan.service import _integer, _number


def _durations(row):
    """Use the aligned request time and retain service completed after closing."""
    pickup, dropoff = row[G.G_RQ_PU], row[G.G_RQ_DO]
    if not pickup and not dropoff:
        return None
    if not pickup or not dropoff:
        raise ValueError(f"Incomplete trip for {row[G.G_RQ_ID]}")
    start, pu, do = _number(row[G.G_RQ_TIME]), _number(pickup), _number(dropoff)
    if not start <= pu <= do:
        raise ValueError(f"Unordered service times for {row[G.G_RQ_ID]}")
    return pu - start, do - pu


def passenger_metrics(directory: Path) -> dict:
    """Summarize service per completed request and sum the native batch timers."""
    standard = directory / "standard"
    params = json.loads((standard / G.G_SC_INP_F).read_text())["scenario_parameters"]
    times = range(params[G.G_SIM_START_TIME], params[G.G_SIM_END_TIME], params[G.G_SIM_TIME_STEP])
    enabled = bool(params.get(G.G_OP_REPO_M))
    am, repo = [], []
    for t, row in zip(times, _rows(standard / "3-0_op-dyn_atts.csv"), strict=True):
        batch = _number(row[G.G_FCTRL_CT_RQB])
        move = _number(row[G.G_FCTRL_CT_REPO]) if enabled else 0.
        if _integer(row["sim_time"]) != t or min(batch, move) < 0:
            raise ValueError(f"Invalid operator timings at {t} in {directory}")
        am.append(batch)
        repo.append(move)

    # Rejections have no pickup. Never include a zero duration for an unserved enquiry.
    trips = [_durations(row) for row in _rows(standard / "1_user-stats.csv")]
    served = np.asarray([trip for trip in trips if trip is not None], dtype=float).reshape(-1, 2)
    result = dict(am_batch_s=math.fsum(am), repo_compute_s=math.fsum(repo))
    for role, values in zip(("wait", "ride"), served.T):
        result[role + "_mean_s"] = float(values.mean()) if len(values) else None
        result[role + "_p95_s"] = float(np.percentile(values, 95)) if len(values) else None
    result["wait_over_600_pct"] = 100 * float((served[:, 0] > 600).mean()) if len(served) else None
    return result


def _passengers(directory):
    """Key native records by ID, preserving OD, time and party size for matching."""
    seen = set()
    for row in _rows(directory / "standard/1_user-stats.csv"):
        rid = _integer(row[G.G_RQ_ID])
        if rid in seen:
            raise ValueError(f"Duplicate request {rid} in {directory}")
        seen.add(rid)
        identity = (_integer(row[G.G_RQ_TIME]), row[G.G_RQ_ORIGIN], row[G.G_RQ_DESTINATION],
                    _integer(row[G.G_RQ_PAX]))
        trip = _durations(row)
        if trip is not None:
            # The broker stores the initial offer unchanged in the native user record.
            operator, _, text = row[G.G_RQ_OFFERS].partition(":")
            fields = dict(item.split(":", 1) for item in text.split(";"))
            wait, ride = _number(fields[G.G_OFFER_WAIT]), _number(fields[G.G_OFFER_DRIVE])
            if operator != "0" or min(wait, ride) < 0:
                raise ValueError(f"Invalid initial offer for {rid} in {directory}")
            trip = (*trip, trip[0] - wait, trip[1] - ride)
        yield rid, identity, trip


def paired_metrics(off: Path, on: Path) -> dict:
    """Compare the same enquiries. Deltas are ON minus OFF for common riders only."""
    # The source hash covers original timestamps before Demand aligns them to batches.
    manifests = [json.loads((root / "manifest.json").read_text()) for root in (off, on)]
    if any(manifests[0][key] != manifests[1][key] for key in ("demand", "start_time", "end_time", "time_step")):
        raise ValueError("OFF and ON demand or simulation windows differ")

    before = {rid: (identity, trip) for rid, identity, trip in _passengers(off)}
    total = len(before)
    if total != manifests[0]["demand"]["requests"]:
        raise ValueError("Request count differs from the demand manifest")
    common_off, common_on, gained, lost = [], [], [], []
    for rid, identity, current in _passengers(on):
        if rid not in before or before[rid][0] != identity:
            raise ValueError(f"OFF/ON request identity mismatch for {rid}")
        _, previous = before.pop(rid)
        if current is None:
            if previous is not None:
                lost.append(previous)
        elif previous is None:
            gained.append(current)
        else:
            common_off.append(previous)
            common_on.append(current)
    if before:
        raise ValueError(f"Missing {len(before)} ON requests")

    result = dict(matched=total, both_served=len(common_off), gained_service=len(gained), lost_service=len(lost),
                  neither_served=total - len(common_off) - len(gained) - len(lost))
    for group, trips in (("matched_off", common_off), ("matched_on", common_on), ("gained", gained), ("lost", lost)):
        values = np.asarray(trips, dtype=float).reshape(-1, 4)
        for i, role in enumerate(("wait", "ride")):
            key = f"{group}_{role}"
            result[key + "_s"] = float(values[:, i].mean()) if trips else None
            result[key + "_mae_s"] = float(np.abs(values[:, i + 2]).mean()) if trips else None
            result[key + "_bias_s"] = float(values[:, i + 2].mean()) if trips else None
    for role in ("wait", "ride"):
        for suffix in ("_s", "_mae_s", "_bias_s"):
            key = role + suffix
            delta = result["matched_on_" + key] - result["matched_off_" + key] if common_off else None
            result["matched_delta_" + key] = delta
    return result
