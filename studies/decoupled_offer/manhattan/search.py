"""Validate the complete Manhattan search and prepare isolated collection cases."""

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.misc import globals as G
from src.misc.config import ConstantConfig, ScenarioConfig
from studies.decoupled_offer.manhattan import inputs


GRID = inputs.STAGE / "manhattan_multiscale.csv"
DAY = 86400
SAMPLES = (10, 20, 50)
FLEETS = (125, 140, 150, 160, 175, 190, 200, 220, 250)
DATES = ("2018-11-12", "2018-11-15", "2018-11-17")
FIELDS = ("demand_date", "sample_pct", "fleet_at_10pct", "policy_id", "design_id", "scenario_name",
          "rq_file", "op_fleet_composition", "op_max_wait_time", "op_max_detour_time_factor",
          "expected_requests", "rq_file_sha256")


def _grid(path):
    """Match every row to its canonical IDs and policy, irrespective of CSV order."""
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected columns in {path}")
        for row in reader:
            name = row["scenario_name"]
            if name in rows or None in row or None in row.values():
                raise ValueError(f"Duplicate or malformed scenario {name}")
            rows[name] = row

    designs = []
    for sample, wait, detour, base, date in product(SAMPLES, (480, 600, 720), (40, 60, 80), FLEETS, DATES):
        fleet = base * sample // 10
        limits = f"w{wait // 60:02d}_x{detour}"
        policy = f"b{base}_{limits}"
        design = f"s{sample}_f{fleet:04d}_{limits}"
        name = f"mh{date.replace('-', '')}_{design}"
        filename = f"{date}_sample_{sample}_1.csv"
        row = rows.pop(name, None)
        if row is None:
            raise ValueError(f"Missing scenario {name}")
        expected = (date, sample, base, policy, design, name, filename, f"default_vehtype:{fleet}", wait, detour)
        for key, value in zip(FIELDS, expected):
            if row[key] != str(value):
                raise ValueError(f"Inconsistent {key} for {name}")
        designs.append(dict(name=name, date=date, sample=sample, fleet=fleet, wait=wait, detour=detour,
                            fleet_at_10pct=base, policy_id=policy, design_id=design, rq_file=filename,
                            rq_file_sha256=row["rq_file_sha256"], daily_requests=int(row["expected_requests"])))
    if rows:
        raise ValueError(f"Unexpected scenario {next(iter(rows))}")
    return designs


def _check_demand(designs, directory, nodes):
    """Read each full day once, including inputs outside a limited smoke run."""
    checked = {}
    for design in designs:
        filename = design["rq_file"]
        if filename not in checked:
            path = directory / filename
            checked[filename] = (inputs._fingerprint(path)["sha256"], inputs._demand(path, DAY, nodes))
        digest, day = checked[filename]
        if design["rq_file_sha256"] != digest or design["daily_requests"] != day["requests"]:
            raise ValueError(f"Demand SHA-256 or request count mismatch for {design['name']} ({filename})")
    return {name: day["counts"] for name, (_, day) in checked.items()}


def _encode(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def _publish(output, files):
    """Publish a complete directory together, or verify every byte before reusing one."""
    if output.exists() and any(output.iterdir()):
        cases = output / "cases"
        if not cases.is_dir() or set(cases.iterdir()) != {output / p for p in files if p != "jobs.jsonl"}:
            raise ValueError(f"Different or incomplete case set in {output}")
        for name, payload in files.items():
            path = output / name
            if not path.is_file() or path.read_bytes() != payload:
                raise ValueError(f"Prepared file differs from current inputs: {path}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "prepared"
        (staging / "cases").mkdir(parents=True)
        for name, payload in files.items():
            (staging / name).write_bytes(payload)
        staging.rename(output)


def prepare(output, *, end=DAY, limit=None, data=inputs.ROOT / "data", grid=GRID, repo_timestep=None):
    """Return jobs ordered by sample, waiting limit and detour. Balance limited runs across tiers."""
    if type(end) is not int or not 0 < end <= DAY or end % 30:
        raise ValueError("end must be a positive multiple of 30 up to 86400")
    designs = all_designs = _grid(Path(grid))
    if limit is not None and (type(limit) is not int or not 0 < limit <= len(designs)):
        raise ValueError(f"limit must be between 1 and {len(designs)}")
    if limit is not None:
        # Keep the same policy/date prefixes at each scale, with any remainder on the smaller tiers.
        n, extra = divmod(limit, len(SAMPLES))
        designs = [d for i, sample in enumerate(SAMPLES)
                   for d in [row for row in designs if row["sample"] == sample][:n + (i < extra)]]

    return _prepare_designs(output, designs, end=end, data=data, repo_timestep=repo_timestep,
                            demand_designs=all_designs)


def _prepare_designs(output, designs, *, end, data, repo_timestep, demand_designs=None):
    """Prepare a validated subset while retaining the full search's demand checks."""
    output = Path(output).resolve()
    network = (Path(data) / "networks" / inputs.NETWORK).resolve(strict=True)
    demand = (Path(data) / "demand" / inputs.DEMAND / "matched" / inputs.NETWORK).resolve(strict=True)
    net = inputs._network(network)
    counts = _check_demand(demand_designs or designs, demand, net["nodes"])
    network_files = {name: inputs._fingerprint(network / "base" / name)["sha256"]
                     for name in ("crs.info", "nodes.csv", "edges.csv", *net["tables"])}
    vehicle = inputs.ROOT / "data/vehicles/default_vehtype.csv"
    with vehicle.open(newline="", encoding="utf-8-sig") as stream:
        if int(dict(csv.reader(stream))["maximum_passengers"]) != 4:
            raise ValueError("Expected the four-seat default vehicle")
    vehicle_sha256 = inputs._fingerprint(vehicle)["sha256"]
    stage, = ScenarioConfig(str(inputs.STAGE / "stage2.csv"))
    stage = ConstantConfig(str(inputs.STAGE / "constant_config_stage2.csv")) + stage
    jobs, files = [], {}
    collection = f"manhattan_multiscale_{end}"
    if repo_timestep is not None:
        collection += f"_repo_{repo_timestep}"
    for design in designs:
        params = inputs._parameters(stage, design, end, repo_timestep=repo_timestep)
        params.update({G.G_OBSERVE_REQUESTS: True, G.G_SKIP_OUTPUT: 0}, show_progress_bar=False)
        arrivals = counts[design["rq_file"]][:end // 30]
        case = dict(design, params=params, network_dir=str(network), demand_dir=str(demand),
                    network_files=network_files, factor=net["factor"], vehicle_sha256=vehicle_sha256,
                    requests=sum(arrivals), counts=arrivals)
        filename = f"cases/{design['name']}.json"
        files[filename] = _encode(case)
        jobs.append(dict(scenario_name=design["name"], case=str(output / filename),
                         collection_id=collection, case_sha256=sha256(files[filename]).hexdigest(),
                         demand_date=design["date"], sample_pct=design["sample"], fleet=design["fleet"],
                         fleet_at_10pct=design["fleet_at_10pct"], policy_id=design["policy_id"],
                         design_id=design["design_id"], wait=design["wait"], detour=design["detour"],
                         rq_file=design["rq_file"], rq_file_sha256=design["rq_file_sha256"],
                         expected_requests=case["requests"], end_time=end))
    files["jobs.jsonl"] = b"".join(map(_encode, jobs))
    _publish(output, files)
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--end", type=int, default=DAY, help="Exclusive arrival cutoff in seconds")
    parser.add_argument("--limit", type=int, help="Select balanced prefixes across the three sample sizes")
    parser.add_argument("--repo-timestep", type=int, help="Enable interruptible AlonsoMoraRepositioning every N seconds")
    args = parser.parse_args(argv)
    jobs = prepare(args.output, end=args.end, limit=args.limit, repo_timestep=args.repo_timestep)
    print(json.dumps(dict(output=str(args.output.resolve()), scenarios=len(jobs),
                          expected_requests=sum(job["expected_requests"] for job in jobs))))


if __name__ == "__main__":
    main()
