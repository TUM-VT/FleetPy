"""Static provenance of one initialized, single-operator collection run."""

from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd
from pyproj import CRS

from src.misc import globals as G


ROOT = Path(__file__).resolve().parents[3]


def file_sha256(path) -> str:
    """Hash a file in bounded memory, including large network matrices."""
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _code_version():
    """Fingerprint local production changes, including untracked Python modules."""
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True)

    if not (ROOT / ".git").exists():
        # An exported source tree has no commit metadata.
        sources = {str(p.relative_to(ROOT)): file_sha256(p)
                   for folder in ("src", "studies/decoupled_offer")
                   for p in (ROOT / folder).rglob("*.py") if "results" not in p.relative_to(ROOT).parts}
        return dict(commit=None, source_sha256=_digest(sources))
    status = git("status", "--porcelain=v1", "--no-renames", "-z", "--untracked-files=all",
                 "--", "src/*.py", "studies/decoupled_offer/*.py", "run_scenarios.py")
    changes = {}
    for entry in status.split("\0"):
        if entry:
            name = entry[3:]
            path = ROOT / name
            changes[name] = file_sha256(path) if path.is_file() else None
    return dict(commit=git("rev-parse", "HEAD").strip(), changes=changes, changes_sha256=_digest(changes))


def _demand(sim):
    """Match Demand's filters before checking for IDs lost to dictionary overwrites."""
    path = Path(sim.dir_names[G.G_DIR_DEMAND]) / sim.scenario_parameters[G.G_RQ_FILE]
    rows = pd.read_csv(path, usecols=[G.G_RQ_ID, G.G_RQ_TIME, G.G_RQ_ORIGIN, G.G_RQ_DESTINATION])
    included = ((rows[G.G_RQ_TIME] >= sim.start_time) & (rows[G.G_RQ_TIME] < sim.end_time)
                & (rows[G.G_RQ_ORIGIN] != rows[G.G_RQ_DESTINATION]))
    ids = rows.loc[included, G.G_RQ_ID].map(int)
    repeated = ids[ids.duplicated()]
    if not repeated.empty:
        raise ValueError(f"Duplicate request ID {repeated.iloc[0]} in {path}")
    loaded = sim.demand.future_requests.values()
    if sum(map(len, loaded)) != len(ids) or set(ids) != {rid for batch in loaded for rid in batch}:
        raise ValueError(f"Loaded requests disagree with {path}")
    return dict(name=path.name, sha256=file_sha256(path), requests=len(ids),
                date=getattr(sim, "case", {}).get("date"), request_time_policy="floor_to_time_step")


def _network(sim, factor):
    """Base tables exclude the router's runtime multiplier, even on Manhattan."""
    engine = sim.routing_engine
    if getattr(engine, "travel_time_file_infos", None) or getattr(engine, "sorted_tt_factor_times", None):
        raise ValueError("A static network is required for collection")
    base = Path(engine.network_name_dir) / "base"
    files = {name: file_sha256(base / name) for name in ("crs.info", "nodes.csv", "edges.csv")}
    crs = (base / "crs.info").read_text().strip()
    matrix = getattr(engine, "tt_table", None)
    if getattr(engine, "tt_numpy", None) is not None:
        matrix = engine.tt_numpy
        base = base.parent / "ff/tables"
        names = ("nn_fastest_tt.npy", "nn_fastest_distance.npy")
    else:
        names = ("tt_matrix.npy", "dis_matrix.npy")
    for name in names:
        if matrix is not None or (base / name).is_file():
            files[name] = file_sha256(base / name)
    return dict(name=sim.scenario_parameters[G.G_NETWORK_NAME], router=type(engine).__name__,
                crs=crs, coordinate_unit=CRS.from_user_input(crs).axis_info[0].unit_name,
                files=files, travel_time_factor=factor, matrix_scaled=False,
                loaded_matrix_shape=list(matrix.shape) if matrix is not None else None)


def _fleet(sim, operator):
    types = {}
    # FleetSimulationBase allocates consecutive IDs in configuration order.
    # Different CSVs can declare the same internal vehicle type.
    first_vid = 0
    for name, count in sim.list_op_dicts[0][G.G_OP_FLEET].items():
        if not count:
            continue
        path = Path(sim.dir_names[G.G_DIR_VEH]) / f"{name}.csv"
        vehicle = operator.sim_vehicles[first_vid]
        types[name] = dict(sha256=file_sha256(path), max_pax=vehicle.max_pax, veh_type=vehicle.veh_type,
                           first_vid=first_vid, count=count)
        first_vid += count
    if first_vid != len(operator.sim_vehicles):
        raise ValueError("Fleet composition differs from the loaded vehicles")
    return dict(size=len(operator.sim_vehicles), vehicle_types=types)


def _native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported manifest value {type(value).__name__}")


def build_manifest(sim, collection_id: str, run_id: str) -> dict:
    """Collect static inputs once, before the first step, with no route queries."""
    if not all(isinstance(value, str) and value.strip() for value in (collection_id, run_id, sim.scenario_name)):
        raise ValueError("Collection, run and scenario identifiers must be nonempty strings")
    operator, = sim.operators
    if operator._last_trigger is not None:
        raise ValueError("Build the manifest before the first simulation step")
    engine = sim.routing_engine
    if operator.routing_engine is not engine:
        raise ValueError("Collection requires a shared routing engine")
    factor = getattr(engine, "_current_tt_factor", getattr(engine, "tt_factor", None))
    factor = 1.0 if factor is None else float(factor)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"Invalid travel time factor {factor}")
    network = _network(sim, factor)
    states = dict(vehicle={str(s.value): s.display_name for s in G.VRL_STATES},
                  plan_stop={str(s.value): s.name for s in G.G_PLANSTOP_STATES},
                  request={str(v): k for k, v in vars(G).items() if k.startswith("G_PRQS_")})
    manifest = dict(schema_version=1, collection_id=collection_id, run_id=run_id,
                    scenario_name=sim.scenario_name, op_id=operator.op_id,
                    start_time=sim.start_time, end_time=sim.end_time, time_step=sim.time_step,
                    code=_code_version(), python=platform.python_version(), solver=operator.solver,
                    scenario_parameters=sim.scenario_parameters, operator_parameters=sim.list_op_dicts[0],
                    relaxation=operator.relaxation, demand=_demand(sim), fleet=_fleet(sim, operator),
                    state_names=states, units=dict(time="s", distance="m"),
                    network_version=_digest(network), travel_time_factor=factor, network=network)
    # Detach nested configuration dictionaries and normalize NumPy scalar values.
    return json.loads(json.dumps(manifest, default=_native, allow_nan=False))
