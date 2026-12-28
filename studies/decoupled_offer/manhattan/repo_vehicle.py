"""Vehicle service hours, mileage and completed repositioning tasks for one Manhattan run."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from src.misc.globals import G_OP_REPO_M, G_OP_REPO_TS, VRL_STATES
from studies.decoupled_offer.collection.run_checks import _rows
from studies.decoupled_offer.collection.serialization import RUN_KEYS, iter_records
from studies.decoupled_offer.manhattan.service import _position


_EPS = 1e-6
_ROUTE = VRL_STATES.ROUTE.display_name
_BOARDING = VRL_STATES.BOARDING.display_name
_REPOSITION = VRL_STATES.REPOSITION.display_name
_TARGET = VRL_STATES.REPO_TARGET.display_name


@dataclass(slots=True)
class _Move:
    end: float
    destination: str
    completed: bool = False


def _vehicle_legs(path, fleet, end):
    """Stream finished legs once. Retain only repositioning drives for the batch audit."""
    last_end = [0.0] * fleet
    moves, previous = {}, {}
    service = occupied = empty_route = repo = 0.0
    total_m = empty_m = repo_m = 0.0
    for row in _rows(path):
        vid, status = int(row["vehicle_id"]), row["status"]
        start, finish = float(row["start_time"]), float(row["end_time"])
        distance, pax = float(row["driven_distance"]), int(row["occupancy"])
        if (row["operator_id"] != "0" or not 0 <= vid < fleet or not 0 <= start <= finish < math.inf
                or start < last_end[vid] - _EPS or not 0 <= distance < math.inf or pax < 0
                or bool(pax) != bool(row["rq_on_board"])):
            raise ValueError(f"Invalid vehicle leg for {vid} at {start}")
        last_end[vid] = finish
        duration = min(finish, end) - min(start, end)
        total_m += distance
        if not pax:
            empty_m += distance
        approach = previous.pop(vid, None)
        if status in (_ROUTE, _BOARDING):
            service += duration
            # At a stop, occupancy still includes passengers about to alight.
            if status == _ROUTE:
                if pax:
                    occupied += duration
                else:
                    empty_route += duration
        elif status in (_REPOSITION, _TARGET):
            if pax or row["locked"] != "False" or row["rq_boarding"] or row["rq_alighting"]:
                raise ValueError(f"Invalid repositioning leg for {vid} at {start}")
            if status == _REPOSITION:
                if (vid, start) in moves or start >= end:
                    raise ValueError(f"Unexpected repositioning start for {vid} at {start}")
                moves[vid, start] = previous[vid] = _Move(finish, row["end_pos"])
                repo += duration
                repo_m += distance
            else:
                # The marker follows its drive even when it is consumed in the next update.
                if (approach is None or abs(approach.end - start) > _EPS or finish != start or distance
                        or row["start_pos"] != row["end_pos"] or approach.destination != row["end_pos"]):
                    raise ValueError(f"Unmatched repositioning target for {vid} at {start}")
                approach.completed = True
    scale = 100 / (fleet * end)
    metrics = dict(vrh=service / (3600 * fleet), utilization_pct=service * scale,
                   occupied_route_pct=occupied * scale, empty_route_pct=empty_route * scale,
                   repo_time_pct=repo * scale, total_km=total_m / 1000, empty_km=empty_m / 1000,
                   repo_km=repo_m / 1000)
    return metrics, moves


def _repositioning(path, manifest, moves):
    """Match starts, active targets and interruptions to the complete vehicle log."""
    end = manifest["end_time"]
    params = manifest["scenario_parameters"]
    started = len(moves)
    completed = sum(m.completed for m in moves.values())
    tail = sum(m.completed and m.end >= end for m in moves.values())
    triggered = interrupted = reassigned_at_arrival = 0
    pending = {}
    if path.exists():
        times = range(0, end, manifest["time_step"])
        for t, batch in zip(times, iter_records(path), strict=True):
            due = t % params[G_OP_REPO_TS] == 0
            new, stopped, active = batch["started"], batch["interrupted"], batch["active"]
            if (any(batch[k] != manifest[k] for k in RUN_KEYS) or batch["sim_time"] != t
                    or batch["snapshot_id"] != f"batch:0:{t}" or batch["triggered"] is not due
                    or (new and not due) or not stopped.keys() <= pending.keys()
                    or stopped.keys() & active.keys() or not new.keys() <= active.keys()):
                raise ValueError(f"Inconsistent repositioning audit at {t}")
            triggered += due
            for vid, (pos, move) in list(pending.items()):
                if vid in stopped:
                    if stopped[vid] != pos or abs(move.end - t) > _EPS:
                        raise ValueError(f"Incorrect interruption for {vid} at {t}")
                    # Dispatch may replace an already reached zero-duration target on the boundary.
                    if move.completed:
                        reassigned_at_arrival += 1
                    else:
                        interrupted += 1
                    del pending[vid]
                elif vid not in active or vid in new:
                    if not move.completed or move.end > t + _EPS:
                        raise ValueError(f"Unfinished repositioning for {vid} at {t}")
                    del pending[vid]
                elif move.end < t - _EPS:
                    raise ValueError(f"Expired repositioning for {vid} at {t}")
            for vid, pos in new.items():
                move = moves.pop((vid, t), None)
                if (move is None or pos[1:] != (None, None)
                        or (move.completed and _position(move.destination) != pos[0])):
                    raise ValueError(f"Incorrect repositioning drive for {vid} at {t}")
                pending[vid] = pos, move
            if active != {vid: pos for vid, (pos, _) in pending.items()}:
                raise ValueError(f"Incorrect active repositioning targets at {t}")
    # No further dispatch occurs after the last batch. All surviving drives must arrive.
    if moves or started != completed + interrupted or any(not m.completed for _, m in pending.values()):
        raise ValueError(f"Unbalanced repositioning tasks in {path.parent.parent}")
    return dict(repo_started=started, repo_completed=completed, repo_interrupted=interrupted,
                repo_triggers=triggered, repo_completed_tail=tail, repo_reassigned_at_arrival=reassigned_at_arrival)


def vehicle_metrics(directory: Path, fleet: int, end: int, enabled: bool) -> dict:
    """Summarize one run starting at zero, including drained tasks in distances and move counts.

    vrh is mean route plus boarding hours per vehicle. All time percentages use
    fleet * end seconds, with every leg clipped at end. Empty km include repositioning.
    """
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    audit = directory / "audit/repositioning.jsonl.gz"
    if (fleet <= 0 or end <= 0 or manifest["fleet"]["size"] != fleet or manifest["op_id"] != 0
            or manifest["start_time"] != 0 or manifest["end_time"] != end or audit.is_file() != enabled
            or bool(manifest["scenario_parameters"].get(G_OP_REPO_M)) != enabled):
        raise ValueError(f"Vehicle metrics inputs disagree with the run in {directory}")
    metrics, moves = _vehicle_legs(directory / "standard/2-0_op-stats.csv", fleet, end)
    metrics.update(_repositioning(audit, manifest, moves))
    return metrics
