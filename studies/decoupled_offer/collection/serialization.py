"""Strict JSON for ordered, typed FleetPy IDs and pre-choice observations.

Records decode to plain dictionaries. Numeric and tuple map keys are stored
as pairs. No class lookup or evaluation is needed to read the files.
"""

import gzip
import json
import math
from dataclasses import fields
from pathlib import Path

from src.observer.batch.BatchResult import InsertionResult
from src.observer.fleet_state.FleetState import (
    FleetState, PlanRequestState, PlanStopState, VehiclePlanState, VehicleRequestState,
    VehicleRouteLegState, VehicleState,
)
from src.observer.request.RequestState import RequestState
from src.observer.validation import is_request_id


RUN_KEYS = ("collection_id", "run_id", "scenario_name", "op_id")
BATCH_KEYS = (*RUN_KEYS, "snapshot_id", "sim_time")

# Keep the raw plan and its passengers, including locked and onboard trips.
# Exclude private paths, cached objectives and any stored historical quote.
_OMIT = {
    FleetState: {"routing_state_reference"},
    VehicleRouteLegState: {"route"},
    VehiclePlanState: {"utility"},
    PlanRequestState: {"offer", "expected_pickup_time", "expected_dropoff_time"},
}
_FIELDS = {
    cls: tuple(f.name for f in fields(cls) if f.name not in _OMIT.get(cls, ()))
    for cls in (FleetState, VehicleState, VehicleRequestState, VehicleRouteLegState, VehiclePlanState,
                PlanStopState, PlanRequestState, RequestState, InsertionResult)
}


def _encode(value):
    kind = type(value)
    if kind in (str, int, float, bool, type(None)):
        return value
    if kind is tuple:
        return {"$tuple": [_encode(v) for v in value]}
    if kind is list:
        return [_encode(v) for v in value]
    if kind in _FIELDS:
        return {name: _encode(getattr(value, name)) for name in _FIELDS[kind]}
    if kind is dict:
        if all(type(k) is str and not k.startswith("$") for k in value):
            return {k: _encode(v) for k, v in value.items()}
        if not all(map(is_request_id, value)):
            raise TypeError("Unsupported mapping key")
        return {"$map": [[_encode(k), _encode(v)] for k, v in value.items()]}
    raise TypeError(f"Unsupported collection value {kind.__name__}")


def dumps(value):
    """Emit one JSON value, also used for rid_struct cells in CSV files."""
    return json.dumps(_encode(value), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _object(pairs):
    if len(pairs) == 1 and pairs[0][0] == "$tuple":
        if type(pairs[0][1]) is not list:
            raise ValueError("Malformed tuple")
        return tuple(pairs[0][1])
    if len(pairs) == 1 and pairs[0][0] == "$map":
        pairs = pairs[0][1]
        if type(pairs) is not list or any(type(p) is not list or len(p) != 2 for p in pairs):
            raise ValueError("Malformed mapping")
    elif any(k.startswith("$") for k, _ in pairs):
        raise ValueError("Unknown reserved key")
    result = {}
    for key, value in pairs:
        if not is_request_id(key) or key in result:
            raise ValueError(f"Invalid or duplicate key {key!r}")
        result[key] = value
    return result


def _finite(text):
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite number {text}")
    return number


def loads(text):
    """Decode plain JSON data, preserving integer, string and nested tuple IDs."""
    return json.loads(text, object_pairs_hook=_object, parse_float=_finite, parse_constant=_finite)


def input_event(identity, network_version, batch):
    """Project only the pre-choice state. Inquiry coverage belongs in audit."""
    return dict(identity, network_version=network_version, fleet_state=batch.fleet_state,
                prediction_request_ids=list(batch.prediction_request_ids),
                reoptimization_request_ids=list(batch.reoptimization_request_ids),
                prediction_requests=list(batch.prediction_requests),
                reoptimization_requests=list(batch.reoptimization_requests))


def iter_records(path):
    """Stream one gzip JSONL file, including the final gzip integrity check."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield loads(line)


def iter_events(directory):
    """Read inputs using only the static manifest and the complete event file."""
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported collection schema")
    times = range(manifest["start_time"], manifest["end_time"], manifest["time_step"])
    records = iter_records(root / "inputs/events.jsonl.gz")
    sources = {}
    for t, event in zip(times, records, strict=True):
        fleet = event["fleet_state"]
        if (any(event[k] != manifest[k] for k in (*RUN_KEYS, "network_version"))
                or event["sim_time"] != t or event["snapshot_id"] != f"batch:{manifest['op_id']}:{t}"
                or any(fleet[k] != event[k] for k in ("op_id", "sim_time", "snapshot_id"))):
            raise ValueError(f"Incorrect input event at {t}")
        for role in ("prediction", "reoptimization"):
            ids = event[f"{role}_request_ids"]
            if len(set(ids)) != len(ids) or ids != [row["rid_struct"] for row in event[f"{role}_requests"]]:
                raise ValueError(f"Incorrect {role} rows at {t}")
        if set(event["prediction_request_ids"]).intersection(event["reoptimization_request_ids"]):
            raise ValueError(f"Overlapping request roles at {t}")
        for row in event["prediction_requests"]:
            rid = row["rid_struct"]
            if not is_request_id(rid) or rid in sources or row["source_snapshot_id"] != event["snapshot_id"]:
                raise ValueError(f"Incorrect first prediction at {t}")
            sources[rid] = event["snapshot_id"]
        for row in event["reoptimization_requests"]:
            rid = row["rid_struct"]
            if not is_request_id(rid) or rid not in sources or row["source_snapshot_id"] != sources[rid]:
                raise ValueError(f"Incorrect reoptimization source at {t}")
        yield event
