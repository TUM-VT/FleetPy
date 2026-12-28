"""Stream one verified decoupled simulation to a new study directory."""

import csv
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from src.misc.globals import G_DIR_OUTPUT, G_OFFER_REJECTION_REASON, G_OP_REPO_M
from src.observer.fleet_state.FleetStateObserver import batch_snapshot_id
from .labels import generate_labels
from .manifest import build_manifest, file_sha256
from .serialization import BATCH_KEYS, RUN_KEYS, dumps, input_event


_OFFER_FIELDS = (*BATCH_KEYS, "rid_struct", "valid_offer", "rejection_reason", "wait_s",
                 "ride_s", "fare", "preview_vid", "choice", "admitted")
_EVENTS = "inputs/events.jsonl.gz"
_ENQUIRIES = "audit/enquiries.jsonl.gz"
_DISPATCH = "audit/dispatch.jsonl.gz"
_REPOSITIONING = "audit/repositioning.jsonl.gz"
_OFFERS = "outcomes/offers.csv"
_LABELS = "outcomes/labels.csv"


def _write_json(path, data):
    text = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def _pending(sim):
    demand, operator = sim.demand, sim.operators[0]
    return dict(active=len(demand.rq_db), waiting=len(demand.waiting_rq), undecided=len(demand.undecided_rq),
                future=sum(map(len, demand.future_requests.values())), operator=len(operator.rq_dict),
                am=len(operator.RPBO_Module.active_requests),
                vehicles=sum(bool(v.pax or v.assigned_route) for v in operator.sim_vehicles))


class Recorder:
    """Consume the detached observation and business results once per completed step."""

    def __init__(self, directory, manifest, stack):
        self.manifest = manifest
        self.identity = {k: manifest[k] for k in RUN_KEYS}
        self.seconds = 0.0
        self.counts = dict(batches=0, enquiries=0, targets=0, admitted=0, reoptimization_rows=0,
                           empty_batches=0, all_rejected_batches=0, insertions=0)

        def compressed(name):
            return stack.enter_context(gzip.open(directory / name, "xt", encoding="utf-8", compresslevel=3))

        self.events = compressed(_EVENTS + ".part")
        self.enquiries = compressed(_ENQUIRIES)
        self.dispatch = compressed(_DISPATCH)
        self.repositioning = (compressed(_REPOSITIONING)
                              if manifest["scenario_parameters"].get(G_OP_REPO_M) else None)
        stream = stack.enter_context((directory / _OFFERS).open("x", newline="", encoding="utf-8"))
        self.offers = csv.writer(stream)
        self.offers.writerow(_OFFER_FIELDS)

    def record_batch(self, sim, sim_time):
        """Check time, membership and assignment before appending this batch."""
        start = perf_counter()
        broker, operator = sim.broker, sim.operators[0]
        observation, result = broker.last_request_batch, operator.last_batch
        manifest = self.manifest
        expected = manifest["start_time"] + self.counts["batches"] * manifest["time_step"]
        snapshot_id = batch_snapshot_id(manifest["op_id"], expected)
        if (sim_time != expected or sim_time >= manifest["end_time"] or observation is None or result is None
                or observation.snapshot_id != snapshot_id or result.snapshot_id != snapshot_id
                or broker.last_snapshot_id != snapshot_id):
            raise ValueError(f"Missing, stale or out-of-order results at {snapshot_id}")
        fleet = observation.fleet_state
        factor = 1.0 if fleet.travel_time_factor is None else fleet.travel_time_factor
        if (fleet.sim_time != sim_time or fleet.op_id != manifest["op_id"]
                or len(fleet.vehicles) != manifest["fleet"]["size"] or factor != manifest["travel_time_factor"]):
            raise ValueError(f"Fleet or network differs from the manifest at {snapshot_id}")

        arrivals = observation.new_request_ids
        quotes = broker.offer_module.get_offer_summaries(snapshot_id)
        choices = broker.last_decisions
        if tuple(choices) != arrivals or quotes.keys() != choices.keys():
            raise ValueError(f"Incomplete offers or decisions at {snapshot_id}")
        targets = tuple(r for r in arrivals if quotes[r][0].offered_waiting_time is not None)
        accepted = tuple(r for r in arrivals if choices[r] == operator.op_id)
        if (targets != observation.prediction_request_ids or accepted != result.admitted
                or tuple(r for r in arrivals if choices[r] is not None) != targets
                or result.assignments.keys() != fleet.active_plan_requests.keys() | set(accepted)
                or set(accepted).difference(result.am_assignments) != {i.rid for i in result.insertions}):
            raise ValueError(f"Offer, booking or dispatch mismatch at {snapshot_id}")

        key = dict(self.identity, snapshot_id=snapshot_id, sim_time=sim_time)
        event = input_event(key, manifest["network_version"], observation)
        self.events.write(dumps(event) + "\n")
        self.enquiries.write(dumps(dict(key, new_request_ids=list(arrivals))) + "\n")
        self.dispatch.write(dumps(dict(key, admitted=list(result.admitted), am_assignments=result.am_assignments,
                                       insertions=result.insertions, assignments=result.assignments)) + "\n")
        if self.repositioning is not None:
            self.repositioning.write(dumps(dict(key, **operator.last_repositioning)) + "\n")
        prefix = tuple(key[k] for k in BATCH_KEYS)
        for rid in arrivals:
            offer, vid = quotes[rid]
            self.offers.writerow((*prefix, dumps(rid), int(offer.offered_waiting_time is not None),
                                  offer.additional_offer_parameters.get(G_OFFER_REJECTION_REASON),
                                  offer.offered_waiting_time, offer.offered_driving_time, offer.fare, vid,
                                  choices[rid], int(choices[rid] == operator.op_id)))

        self.counts["batches"] += 1
        self.counts["enquiries"] += len(arrivals)
        self.counts["targets"] += len(targets)
        self.counts["admitted"] += len(accepted)
        self.counts["reoptimization_rows"] += len(observation.reoptimization_requests)
        self.counts["empty_batches"] += int(not arrivals)
        self.counts["all_rejected_batches"] += int(bool(arrivals) and not targets)
        self.counts["insertions"] += len(result.insertions)
        self.seconds += perf_counter() - start


def _files(directory, *, staged=False):
    names = ["manifest.json", _EVENTS, _ENQUIRIES, _DISPATCH, _OFFERS, _LABELS,
             "standard/00_config.json", "standard/2_vehicle_types.csv", "standard/final_state.csv"]
    for name in ("standard/1_user-stats.csv", "standard/2-0_op-stats.csv", _REPOSITIONING):
        if (directory / name).is_file():
            names.append(name)
    files = {}
    for name in names:
        path = directory / (name + ".part" if staged and name == _EVENTS else name)
        files[name] = dict(bytes=path.stat().st_size, sha256=file_sha256(path))
    return files


def verify_collection(directory):
    """Check the completion marker and artifact hashes before consuming a run."""
    root = Path(directory)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (summary["success"] is not True or (root / "failure.json").exists()
            or any(summary[k] != manifest[k] for k in RUN_KEYS) or summary["files"] != _files(root)):
        raise ValueError(f"Incomplete or changed collection at {root}")
    return summary


def record_simulation(sim, directory, *, collection_id, run_id=None):
    """Run an initialized simulation with native output in directory/standard.

    The caller owns simulation construction. Use a fresh directory, enable
    observe_requests and leave native output enabled for tail reconciliation.
    """
    directory = Path(directory).resolve()
    if (sim._started or sim.skip_output or sim.broker.request_observer is None
            or sim.batch_callback is not None or Path(sim.dir_names[G_DIR_OUTPUT]).resolve() != directory / "standard"):
        raise ValueError("Expected a fresh observed simulation with native output in directory/standard")
    for name in ("manifest.json", "summary.json", "failure.json", "inputs", "outcomes", "audit"):
        if (directory / name).exists():
            raise FileExistsError(directory / name)
    started = perf_counter()
    stage = "manifest"
    try:
        manifest = build_manifest(sim, collection_id, uuid4().hex if run_id is None else run_id)
        _write_json(directory / "manifest.json", manifest)
        stage = "simulation"
        for name in ("inputs", "outcomes", "audit"):
            (directory / name).mkdir()
        initialized = perf_counter()
        with ExitStack() as stack:
            recorder = Recorder(directory, manifest, stack)
            sim.batch_callback = recorder.record_batch
            try:
                sim.run()
            finally:
                sim.batch_callback = None
        drained = perf_counter()
        pending = _pending(sim)
        counts = recorder.counts
        if (any(pending.values()) or counts["batches"] != len(range(sim.start_time, sim.end_time, sim.time_step))
                or counts["enquiries"] != manifest["demand"]["requests"]):
            raise ValueError(f"Incomplete run: {counts}, pending={pending}")

        stage = "labels"
        labels = generate_labels(directory)
        if any(labels[k] != counts[k] for k in ("enquiries", "targets", "admitted")) or (
                labels["completed"] != counts["admitted"]):
            raise ValueError(f"Label counts do not match simulation: {labels}, {counts}")
        labeled = perf_counter()
        stage = "finalization"
        files = _files(directory, staged=True)
        timing = dict(manifest=initialized - started, simulation=drained - initialized,
                      recording_within_simulation=recorder.seconds, labels=labeled - drained,
                      total=perf_counter() - started)
        summary = dict(recorder.identity, success=True, counts={**counts, **labels}, pending=pending,
                       seconds=timing, files=files)
        marker = directory / "summary.json.part"
        _write_json(marker, summary)
        (directory / (_EVENTS + ".part")).rename(directory / _EVENTS)
        marker.rename(directory / "summary.json")
        return summary
    except Exception as exc:
        _write_json(directory / "failure.json", dict(stage=stage, error=f"{type(exc).__name__}: {exc}"))
        raise
