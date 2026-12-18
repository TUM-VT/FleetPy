"""Check repeatability of two completed Stage 2.5 validations, excluding worker identity and log timing."""
import argparse
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path


def compare(job):
    first, second, relative = job
    hashes = [sha256((root / relative).read_bytes()).hexdigest() for root in (first, second)]
    return dict(path=str(relative), same=hashes[0] == hashes[1], hashes=hashes)


def read(root, name):
    return json.loads((root / name).read_text())


def comparable(root):
    data = read(root, "summary.json")
    for result in data["cases"].values():
        result.pop("pid")
    return data


def evidence(root):
    paths = {Path("checks.csv")}
    for pattern in ("*/trace.json", "*/requests.csv", "*/batches.csv"):
        paths.update(p.relative_to(root) for p in root.glob(pattern))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = (args.first, args.second)
    if args.first.samefile(args.second) or args.workers < 1:
        parser.error("Choose two distinct completed runs and a positive worker count")
    a, b = [read(root, "manifest.json") for root in roots]
    left, right = map(comparable, roots)
    files, other = map(evidence, roots)
    required = {Path(case) / "trace.json" for case in a["cases"]}
    checks = dict(same_code=a["commit"] == b["commit"] and a["hashes"] == b["hashes"],
                  same_cases=a["cases"] == b["cases"], complete=bool(required) and required <= files == other,
                  no_errors=all(not d["totals"].get("error") for d in (left, right)),
                  same_assessments=left == right)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(compare, [(args.first, args.second, p) for p in sorted(files & other)])
    checks["byte_equal"] = all(r["same"] for r in rows)
    data = dict(workers=[a["workers"], b["workers"]], checks=checks, files=rows)
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    print(checks, len(rows), "file pairs")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
