"""Prepare eight days of Manhattan tiers and matched single-factor comparisons."""

import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from src.misc import globals as G
from src.misc.config import ConstantConfig, ScenarioConfig


ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / "studies/decoupled_offer/scenarios"
ML_STUDY = "ml_service_prediction_service_design_search"
NETWORK = "Manhattan_2019_corrected"
DEMAND = "Manhattan_2018"
FACTOR = "2018-11-12_mean_tt_factor.csv"
DAYS = tuple(range(11, 19))
# Demand sample and maximum detour are percentages. Maximum wait is in seconds.
TIERS = {
    "light":     dict(sample=10, fleet=180, wait=300, detour=30),
    "medium":    dict(sample=20, fleet=350, wait=480, detour=40),
    "reference": dict(sample=50, fleet=750, wait=720, detour=60),
}
COMPARISON_DAYS = (12, 17)
CHANGES = {"fleet": (250, 500), "wait": (240, 720), "detour": (20, 80), "sample": (10,)}
AM = dict(G_RA_RP_BATCH_OPT="AlonsoMora", G_RA_REOPT_TS=30, G_OP_LOCK_VID=False,
          G_RA_TB_TO_PER_VEH=1, G_RA_MAX_TOUR=4, G_RA_MAX_EXH_DARP=4, G_RA_OPT_TO=30,
          G_RA_HEU="after_opt_rv_best_v2rb", G_RA_MAX_VR=10)


def _source_name(day):
    return f"man20260729_11{day:02d}_f0750_w12_x60"


def _grid(smoke, stress=False):
    """Derive each comparison directly from that day's medium design."""
    rows = []
    for day in DAYS:
        if (smoke or stress) and day != COMPARISON_DAYS[0]:
            continue
        date = f"2018-11-{day:02d}"

        def append(variant, settings, base=None):
            if not all(type(value) is int and value > 0 for value in settings.values()):
                raise ValueError(f"Invalid grid settings: {settings}")
            name = (f"mh_201811{day:02d}_s{settings['sample']}_f{settings['fleet']}"
                    f"_w{settings['wait']}_d{settings['detour']}")
            rows.append(dict(name=name, date=date, tier="medium" if base else variant,
                             variant=variant, base=base, source=_source_name(day), **settings))
            return name

        if stress:
            for fleet in (12, 24, 48):
                append("stress", {**TIERS["medium"], "fleet": fleet})
            continue
        names = {tier: append(tier, settings) for tier, settings in TIERS.items()}
        if day in COMPARISON_DAYS:
            for key, values in CHANGES.items():
                for value in values:
                    append("demand" if key == "sample" else key, {**TIERS["medium"], key: value}, names["medium"])
    if len({row["name"] for row in rows}) != len(rows):
        raise ValueError("Duplicate combinations in the Manhattan grid")
    return rows


def _fingerprint(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def _source_configs(constant, tables):
    """Retain the original unlocked F750 rows for provenance only."""
    base = ConstantConfig(str(constant)) if constant.is_file() else {}
    base.update(study_name=ML_STUDY, n_cpu_per_sim=1, evaluate=1, log_level="warning", keep_old=False)
    required = {_source_name(day) for day in DAYS}
    sources = {}
    for path in tables:
        for row in ScenarioConfig(str(path)):
            name = row["scenario_name"]
            if name not in required:
                continue
            if name in sources:
                raise ValueError(f"Duplicate unlocked scenario {name}")
            config = {**base, **row, "skip_file_writing": 0}
            sources[name] = dict(table=path.name, params=config)
    return sources


def _network(path):
    if any(entry.name.isdigit() for entry in path.iterdir()):
        raise ValueError(f"Unexpected time-dependent network folders under {path}")
    with (path / FACTOR).open(newline="", encoding="utf-8-sig") as stream:
        row, = csv.DictReader(stream)
    factor = float(row["travel_time_factor"])
    if float(row["simulation_time"]) != 0 or not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"Unexpected daily travel time factor in {path / FACTOR}")
    base = path / "base"
    with (base / "nodes.csv").open(newline="", encoding="utf-8-sig") as stream:
        nodes = [int(r["node_index"]) for r in csv.DictReader(stream)]
    if nodes != list(range(4411)):
        raise ValueError(f"Unexpected Manhattan node indices in {base}")
    tables = {}
    for filename in ("tt_matrix.npy", "dis_matrix.npy"):
        table = np.load(base / filename, mmap_mode="r", allow_pickle=False)
        if table.shape != (len(nodes), len(nodes)):
            raise ValueError(f"Wrong matrix shape {table.shape} in {base / filename}")
        indices = np.linspace(0, len(nodes) - 1, 32, dtype=int)
        sample = table[np.ix_(indices, indices)]
        if not np.isfinite(sample).all() or (sample < 0).any():
            raise ValueError(f"Invalid sampled OD costs in {base / filename}")
        tables[filename] = dict(shape=list(table.shape), dtype=str(table.dtype), sampled_cells=sample.size)
    return dict(nodes=len(nodes), factor=factor, factor_file=FACTOR, tables=tables)


def _demand(path, end, node_count):
    """Apply Demand's half-open window and OD filter before flooring to 30 s."""
    counts = [0] * (end // 30)
    seen = set()
    same_od = filtered = outside = 0
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            rid, t, origin, destination = (int(row[k]) for k in ("request_id", "rq_time", "start", "end"))
            if rid in seen:
                raise ValueError(f"{path}:{line} duplicate request {rid}")
            if not (0 <= t < 86400 and 0 <= origin < node_count and 0 <= destination < node_count):
                raise ValueError(f"{path}:{line} invalid departure time or node for request {rid}")
            seen.add(rid)
            same_od += int(origin == destination)
            if t >= end:
                outside += 1
            elif origin == destination:
                filtered += 1
            else:
                counts[t // 30] += 1
    if not sum(counts):
        raise ValueError(f"No valid requests before {end} in {path}")
    return dict(rows=len(seen), same_od=same_od, outside_window=outside, same_od_in_window=filtered,
                requests=sum(counts), counts=counts)


def _parameters(stage, design, end, *, repo_timestep=None):
    # The stage configuration owns the control path. Do not copy repositioning,
    # ML collectors, zone definitions or dynamics from the source scenarios.
    params = dict(stage)
    params.update({getattr(G, key): value for key, value in AM.items()})
    params.update(study_name="decoupled_offer", scenario_name=design["name"], log_level="warning",
                  network_type="NetworkPartialPreprocessed", network_name=NETWORK, demand_name=DEMAND,
                  rq_file=f"{design['date']}_sample_{design['sample']}_1.csv",
                  start_time=0, end_time=end, time_step=30, user_max_decision_time=30,
                  evaluation_int_start=0, evaluation_int_end=end, evaluate=0, skip_file_writing=0,
                  random_seed=0, n_cpu_per_sim=1, replay_flag=False, keep_old=False,
                  op_fleet_composition={"default_vehtype": design["fleet"]},
                  op_max_wait_time=design["wait"], op_max_detour_time_factor=design["detour"],
                  op_base_fare=0, op_time_fare=0, op_distance_fare=0, op_min_standard_fare=100,
                  verify_fleet_state_consistency=True, op_constraint_relaxation={"waiting": "unlimited"},
                  op_vr_control_func_dict=dict(func_key="distance_and_user_times_with_walk", vot=0.45833))
    if repo_timestep is not None:
        if type(repo_timestep) is not int or repo_timestep <= 0 or repo_timestep % params[G.G_SIM_TIME_STEP]:
            raise ValueError("Repositioning interval must be a positive multiple of the Manhattan step")
        params.update({G.G_OP_REPO_M: "AlonsoMoraRepositioning", G.G_OP_REPO_TS: repo_timestep,
                       G.G_OP_REPO_TH_DEF: [0, 2700], G.G_OP_REPO_LOCK: False})
    return params


def prepare(ml_root: Path, output: Path, smoke: bool, stress=False, *, repo_timestep=None) -> list[dict]:
    """Preflight shared files once and save the complete effective configuration of each run."""
    ml_root = ml_root.resolve(strict=True)
    scenarios = ml_root / "studies" / ML_STUDY / "scenarios"
    constant = scenarios / "step00_const_man_static.yaml"
    tables = [p for part in ("collection", "remaining")
              if (p := scenarios / f"manhattan_20260729_{part}.csv").is_file()]
    stage_constant, stage_table = STAGE / "constant_config_stage2.csv", STAGE / "stage2.csv"
    stage_row, = ScenarioConfig(str(stage_table))
    stage = ConstantConfig(str(stage_constant)) + stage_row
    sources = _source_configs(constant, tables)
    network_dir = (ml_root / "data/networks" / NETWORK).resolve(strict=True)
    demand_dir = (ml_root / "data/demand" / DEMAND / "matched" / NETWORK).resolve(strict=True)
    network = _network(network_dir)
    files = [*tables, stage_constant, stage_table, network_dir / FACTOR]
    if constant.is_file():
        files.append(constant)
    files.extend(network_dir / "base" / f for f in ("nodes.csv", "edges.csv", "crs.info", *network["tables"]))
    vehicle_path = ROOT / "data/vehicles/default_vehtype.csv"
    files.append(vehicle_path)
    with vehicle_path.open(newline="", encoding="utf-8-sig") as stream:
        vehicle = dict(csv.reader(stream))
    if int(vehicle["maximum_passengers"]) != 4:
        raise ValueError("Expected the four-seat default vehicle")

    # Native average ride distance needs a completed trip within the evaluation interval.
    end = 900 if smoke or stress else 86400
    demand, differences, cases = {}, {}, []
    grid = _grid(smoke, stress)
    for design in grid:
        name = design["name"]
        source = sources.get(design["source"])
        original = source["params"] if source else {}
        if not source:
            design["source"] = None
        params = _parameters(stage, design, end, repo_timestep=repo_timestep)
        differences[name] = ({k: dict(original=original.get(k), stage2=params.get(k))
                              for k in sorted(original.keys() | params.keys()) if original.get(k) != params.get(k)}
                             if source else None)
        filename = params["rq_file"]
        if filename not in demand:
            files.append(demand_dir / filename)
            demand[filename] = _demand(demand_dir / filename, end, network["nodes"])
        day_input = demand[filename]
        cases.append(dict(design, params=params, factor=network["factor"], network_dir=str(network_dir),
                          demand_dir=str(demand_dir), requests=day_input["requests"],
                          counts=day_input["counts"].copy()))

    columns = ["name", "date", "tier", "variant", "sample", "fleet", "wait", "detour", "base", "source",
               "rq_file", "start_time", "end_time", "time_step", "requests"]
    report = dict(smoke=smoke, stress=stress, ml_root=str(ml_root), files={str(f): _fingerprint(f) for f in files},
                  network=network, vehicle=vehicle, demand=demand, am_keys={k: getattr(G, k) for k in AM},
                  source_configs=sources, source_constants_available=constant.is_file(),
                  missing_sources=sorted({_source_name(day) for day in DAYS} - sources.keys()),
                  differences=differences, cases=cases)
    payload = json.dumps(report, allow_nan=False, indent=2)
    with (output / "grid.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for case in cases:
            writer.writerow({**case, **case["params"]})
    with (output / "inputs.json").open("x") as stream:
        stream.write(payload + "\n")
    return cases
