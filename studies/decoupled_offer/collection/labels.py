"""Join pre-choice offers to actual FleetPy passenger and vehicle events offline."""

import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.observer.fleet_state.FleetStateObserver import batch_snapshot_id
from src.observer.validation import is_request_id
from .serialization import BATCH_KEYS, RUN_KEYS, dumps, loads


_KEY = (*BATCH_KEYS, "rid_struct")
_LABELS = _KEY + ("source_snapshot_id", "status", "admitted", "vehicle_id", "pickup_time",
                  "dropoff_time", "completed", "tail_pickup", "tail_dropoff", "wait_s", "ride_s",
                  "wait_valid", "ride_valid")


@dataclass(slots=True)
class _Trip:
    rid_struct: str
    time: int
    choice: int | None
    user_seen: bool = False
    vid: int | None = None
    pu: float | None = None
    do: float | None = None
    origin: str = ""
    destination: str = ""
    boarded: bool = False
    alighted: bool = False


def _rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if not set(required).issubset(names) or len(names) != len(set(names)):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Incomplete or extra fields in {path.name} at row {reader.line_num}")
            yield row


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite number {text!r}")
    return value


def _integer(text):
    # Pandas writes nullable integer columns as floats in some output chunks.
    value = _number(text)
    if not value.is_integer():
        raise ValueError(f"Nonintegral value {text!r}")
    return int(value)


def _read_offers(path, run, start, end, step):
    trips = {}
    choices = {"": None, "-1": -1, "0": 0}
    for row in _rows(path, _KEY + ("valid_offer", "choice", "admitted")):
        if tuple(row[key] for key in RUN_KEYS) != run:
            raise ValueError(f"Offer belongs to another run: {row['snapshot_id']}")
        t = int(row["sim_time"])
        if not start <= t < end or (t - start) % step or row["snapshot_id"] != batch_snapshot_id(0, t):
            raise ValueError(f"Invalid offer snapshot {row['snapshot_id']} at {t}")
        rid = loads(row["rid_struct"])
        # Native passenger records use str(rid) and vehicle lists use semicolon separators.
        key = str(rid)
        if not is_request_id(rid) or not key or ";" in key or key in trips:
            raise ValueError(f"Duplicate or ambiguous native request ID {key!r}")
        choice = row["choice"]
        if (choice not in choices or row["valid_offer"] != str(int(choice != ""))
                or row["admitted"] != str(int(choice == "0"))):
            raise ValueError(f"Inconsistent offer and booking for {key}")
        trips[key] = _Trip(dumps(rid), t, choices[choice])
    return trips


def _read_users(path, trips):
    fields = ("request_id", "rq_time", "decision_time", "chosen_operator_id", "operator_id",
              "vehicle_id", "pickup_time", "dropoff_time", "start", "end")
    for row in _rows(path, fields):
        key = row["request_id"]
        trip = trips.get(key)
        if trip is None or trip.user_seen:
            raise ValueError(f"Unknown or duplicate passenger {key}")
        trip.user_seen = True
        chosen = _integer(row["chosen_operator_id"]) if row["chosen_operator_id"] else None
        if chosen != trip.choice or _number(row["decision_time"]) != trip.time or _number(row["rq_time"]) > trip.time:
            raise ValueError(f"Passenger decision disagrees with offer for {key}")
        if chosen != 0:
            if any(row[k] for k in ("operator_id", "vehicle_id", "pickup_time", "dropoff_time")):
                raise ValueError(f"Unbooked passenger {key} has service records")
            continue
        if not all(row[k] for k in ("operator_id", "vehicle_id", "pickup_time", "dropoff_time")):
            raise ValueError(f"Missing booked service for {key}")
        trip.vid = _integer(row["vehicle_id"])
        trip.pu, trip.do = _number(row["pickup_time"]), _number(row["dropoff_time"])
        trip.origin = row.get("pickup_location") or row["start"]
        trip.destination = row.get("dropoff_location") or row["end"]
        if (_integer(row["operator_id"]) != 0 or trip.vid < 0 or not trip.origin or not trip.destination
                or not trip.time <= trip.pu <= trip.do):
            raise ValueError(f"Invalid booked service for {key}")


def _check_legs(path, trips):
    fields = ("operator_id", "vehicle_id", "status", "start_time", "end_time",
              "start_pos", "end_pos", "rq_boarding", "rq_alighting")
    for row in _rows(path, fields):
        if _integer(row["operator_id"]) != 0:
            raise ValueError("Unexpected operator in vehicle records")
        if not row["rq_boarding"] and not row["rq_alighting"]:
            continue
        vid, t, pos = _integer(row["vehicle_id"]), _number(row["start_time"]), row["start_pos"]
        if (row["status"] not in ("boarding", "boarding_with_charging") or pos != row["end_pos"]
                or t > _number(row["end_time"])):
            raise ValueError(f"Invalid passenger stop on vehicle {vid} at {t}")
        # Both passenger times refer to the start of the corresponding stop.
        for event in ("rq_boarding", "rq_alighting"):
            if not row[event]:
                continue
            for key in row[event].split(";"):
                trip = trips.get(key)
                if trip is None or trip.vid != vid:
                    raise ValueError(f"Unknown passenger or wrong vehicle for {event} {key}")
                if event == "rq_boarding":
                    matches = not trip.boarded and pos == trip.origin and abs(t - trip.pu) <= 1e-6
                    trip.boarded = True
                else:
                    matches = trip.boarded and not trip.alighted and pos == trip.destination and abs(t - trip.do) <= 1e-6
                    trip.alighted = True
                if not matches:
                    raise ValueError(f"Duplicate or inconsistent {event} for {key} at {t}")


def generate_labels(directory: Path) -> dict:
    """Check all enquiries, then publish labels in offer order without overwriting an earlier result."""
    output = directory / "outcomes" / "labels.csv"
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    run = tuple(str(manifest[key]) for key in RUN_KEYS)
    start, end, step = (manifest[key] for key in ("start_time", "end_time", "time_step"))
    if (not all(isinstance(manifest[k], str) and manifest[k].strip() for k in RUN_KEYS[:-1])
            or run[-1] != "0" or any(type(v) is not int for v in (start, end, step))
            or step <= 0 or start >= end or start % step or end % step):
        raise ValueError("Invalid collection identity or simulation clock")
    trips = _read_offers(output.with_name("offers.csv"), run, start, end, step)
    if len(trips) != manifest.get("demand", {}).get("requests", len(trips)):
        raise ValueError("Enquiry count differs from the demand manifest")
    users = directory / "standard" / "1_user-stats.csv"
    legs = directory / "standard" / "2-0_op-stats.csv"
    admitted = sum(trip.choice == 0 for trip in trips.values())
    # Native FleetPy only creates a CSV when it has rows to flush.
    if trips or users.exists():
        _read_users(users, trips)
    if admitted or legs.exists():
        _check_legs(legs, trips)
    counts = dict(enquiries=len(trips), targets=0, admitted=admitted, completed=0, tail_pickups=0, tail_dropoffs=0)
    with NamedTemporaryFile("w", dir=output.parent, encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(_LABELS)
        for key, trip in trips.items():
            if not trip.user_seen:
                raise ValueError(f"Missing passenger record for {key}")
            booked = trip.choice == 0
            if booked and not (trip.boarded and trip.alighted):
                raise ValueError(f"Missing vehicle event for booked request {key}")
            snapshot = batch_snapshot_id(0, trip.time)
            target = trip.choice is not None
            status = "completed" if booked else "passenger_declined" if target else "no_service"
            wait = trip.pu - trip.time if trip.pu is not None else None
            ride = trip.do - trip.pu if trip.pu is not None and trip.do is not None else None
            tail_pu = int(trip.pu is not None and trip.pu >= end)
            tail_do = int(trip.do is not None and trip.do >= end)
            counts["targets"] += target
            counts["completed"] += booked
            counts["tail_pickups"] += tail_pu
            counts["tail_dropoffs"] += tail_do
            writer.writerow((*run, snapshot, trip.time, trip.rid_struct, snapshot if target else None, status,
                             int(booked), trip.vid, trip.pu, trip.do, int(booked), tail_pu, tail_do,
                             wait, ride, int(wait is not None), int(ride is not None)))
        stream.flush()
        # A same-directory hard link publishes the entire file atomically and fails if a competing writer won.
        os.link(stream.name, output)
    return counts
