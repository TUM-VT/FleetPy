"""Audit each saved day independently of its live FleetPy objects."""
from collections import Counter
import csv
import json
from pathlib import Path
import traceback


def audit_batches(case, output):
    """Match the arrival timeline to every frozen state, AM solve and insertion commit."""
    checks, findings, metrics, hourly = {}, [], Counter(), {}

    def check(key, passed, t):
        if not passed and checks.get(key, True):
            findings.append(f"First failed {key} at {t} s")
        checks[key] = checks.get(key, True) and bool(passed)

    expected = case["counts"]
    params = case["params"]
    with (output / "batches.jsonl").open() as stream:
        for index, line in enumerate(stream):
            b = json.loads(line)
            t = b["time"]
            check("arrival_grid", index < len(expected) and expected[index] == b["arrivals"]
                  and t == params["start_time"] + params["time_step"] * index, t)
            check("freeze", b["snapshots"] == b["solves"] == 1 and b["snapshot"] == f"batch:0:{t}"
                  and b["verification"] == "passed" and b["frozen"] and b["frozen"] == b["solver"], t)
            admitted = set(b["accepted"])
            check("choice_and_admission", b["valid"] == b["choices"] == b["registered"] ==
                  len(b["accepted"]) == len(admitted) <= b["arrivals"], t)
            check("am_scope", sorted(b["unassigned"]) == sorted(admitted)
                  and set(b["am_new"]) <= admitted and len(set(b["am_new"])) == len(b["am_new"]), t)
            # All arrivals share one rounded request time in this 30 s controller.
            queue = sorted(admitted.difference(b["am_new"]))
            check("queue_and_commits", b["insertions"] == queue == [entry[0] for entry in b["commits"]]
                  and b["installs"] == len(queue) + 1 and 0 <= b["retries"] <= len(queue), t)
            check("commitments", b["assigned"] == b["active"] == b["old"] + len(admitted), t)
            metrics.update(ticks=1, arrivals=b["arrivals"], am_new=len(b["am_new"]),
                           committed=len(queue), retries=b["retries"], changes=len(b["reassigned"]),
                           empty=int(not b["arrivals"]),
                           multi_insert_batches=int(len(queue) > 1), with_old=int(b["old"] > 0))
            metrics["max_queue"] = max(metrics["max_queue"], len(queue))
            hour = t // 3600
            row = hourly.setdefault(hour, Counter(hour=hour))
            row.update(ticks=1, arrivals=b["arrivals"], accepted=len(admitted),
                       no_service=b["arrivals"] - b["valid"], am_new=len(b["am_new"]),
                       inserted=len(queue), multi_insert_batches=int(len(queue) > 1),
                       reassignments=len(b["reassigned"]), old_commitments_sum=b["old"])
            row["max_queue"] = max(row["max_queue"], len(queue))
            row["max_active"] = max(row["max_active"], b["active"])
    if hourly:
        _save_csv(output / "hourly.csv", list(hourly.values()))
    end = json.loads((output / "end.json").read_text())
    check("all_steps", metrics["ticks"] == len(expected) == end["ticks"]
          and metrics["arrivals"] == case["requests"] == end["requests"], "end")
    check("drained", not end["failed"] and not any(end["pending"].values()), "end")
    metrics["tail_steps"] = end["tail_updates"]
    metrics["live_issues"] = end["issues"]
    checks["live_checks"] = end["issues"] == 0
    if end["issues"]:
        with (output / "issues.jsonl").open() as stream:
            for i, line in enumerate(stream):
                if i == 5:
                    break
                row = json.loads(line)
                findings.append(f"{row['stage']} at {row['time']} s: {row['reason']}")
    return dict(checks=checks, findings=findings, metrics=dict(metrics))


def _paired_service(first, second):
    """Compare common travellers only after verifying their time and both OD nodes."""
    from .service import _integer

    def trips(folder):
        with (folder / "standard/1_user-stats.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (_integer(row["request_id"]), _integer(row["rq_time"]), row["start"], row["end"])
                times = None
                if row["pickup_time"] and row["dropoff_time"]:
                    pu, do = float(row["pickup_time"]), float(row["dropoff_time"])
                    times = pu - key[1], do - pu
                yield key, times

    base = dict(trips(first))
    matched = both = added = lost = 0
    wait = ride = 0.
    for key, times in trips(second):
        if key not in base:
            continue
        before = base[key]
        matched += 1
        added += int(before is None and times is not None)
        lost += int(before is not None and times is None)
        if before is not None and times is not None:
            both += 1
            wait += times[0] - before[0]
            ride += times[1] - before[1]
    same_initial = (first / "initial.csv").read_bytes() == (second / "initial.csv").read_bytes()
    return dict(reference_requests=len(base), matched=matched, same_initial=same_initial,
                both_served=both, gained_service=added, lost_service=lost,
                matched_delta_wait_s=wait / both if both else None, matched_delta_ride_s=ride / both if both else None)


def analyze(case, output: Path):
    from .service import audit_service

    batch = audit_batches(case, output)
    service = audit_service(case, output)
    metrics = dict(batch["metrics"], **service["metrics"])
    checks = dict(batch["checks"], **{"service_" + k: v for k, v in service["checks"].items()})
    findings = batch["findings"] + service["findings"]
    checks["dispatch_to_service"] = (metrics["committed"] == metrics["inserted"]
                                     and metrics["changes"] == metrics["vehicle_changes"]
                                     and metrics["am_new"] + metrics["committed"] == metrics["accepted"]
                                     == metrics["served"])
    if case["base"]:
        base = output.parent / case["base"]
        if (base / "simulation.json").is_file():
            try:
                pair = metrics["pair"] = _paired_service(base, output)
                if case["variant"] != "demand":
                    checks["same_requests"] = pair["matched"] == pair["reference_requests"] == case["requests"]
                if case["variant"] != "fleet":
                    checks["same_initial_fleet"] = pair["same_initial"]
            except (OSError, KeyError, ValueError) as exc:
                # A malformed reference must not erase the independent scenario audit.
                traceback.print_exc()
                findings.append(f"Could not match the reference day: {exc}")
    try:
        # Keep standard evaluation separate from the event-based completion audit.
        from src.evaluation.standard import standard_evaluation
        standard_evaluation(str(output / "standard"))
        checks["standard_evaluation"] = (output / "standard/standard_eval.csv").is_file()
    except Exception as exc:
        traceback.print_exc()
        checks["standard_evaluation"] = False
        findings.append(f"Standard evaluation: {type(exc).__name__}: {exc}")
    failed = [k for k, v in checks.items() if not v]
    return dict(status="review" if failed or findings else "pass", checks=checks, metrics=metrics,
                failures=failed, findings=findings)


def _save_csv(path, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    # Like service.csv, these derived tables can be rebuilt from the same raw traces.
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)


def _flat(data, prefix=""):
    for k, v in data.items():
        key = prefix + k
        if isinstance(v, dict):
            yield from _flat(v, key + "_")
        elif isinstance(v, (int, float)):
            yield key, v


def summarize(output, cases, rows):
    """Include every failed day in the denominator of the execution report."""
    records, pairs, notes = {}, [], []
    for case, state in zip(cases, rows, strict=True):
        name, params = case["name"], case["params"]
        record = dict(name=name, date=case["date"], sample=case["sample"], fleet=case["fleet"],
                      wait=params["op_max_wait_time"], detour=params["op_max_detour_time_factor"],
                      variant=case["variant"], status=state["status"], expected=case["requests"])
        folder = output / name
        if state["status"] == "error":
            failure = json.loads((folder / "failure.json").read_text())
            notes.append(f"- {name} · {failure['phase']} · {failure['error'][:450]}  [{name}/failure.json]({name}/failure.json)")
        else:
            audit = json.loads((folder / "audit.json").read_text())
            record.update(_flat(audit["metrics"]))
            record["service_rate"] = record["served"] / case["requests"]
            record["insertion_share"] = record["inserted"] / record["accepted"] if record["accepted"] else None
            if state["status"] == "review":
                causes = " · ".join(audit["failures"] + audit["findings"])
                notes.append(f"- {name} · {causes[:600]}  [audit.json]({name}/audit.json)")
        records[name] = record
    _save_csv(output / "scenarios.csv", list(records.values()))

    for case in cases:
        base = case["base"]
        if not base:
            continue
        name = case["name"]
        left, right = records[base], records[name]
        usable = left["status"] == right["status"] == "pass"
        pair = dict(date=case["date"], factor=case["variant"], reference=base, variant=name,
                    reference_status=left["status"], variant_status=right["status"], both_pass=usable)
        if usable:
            for k in ("service_rate", "insertion_share", "wait_error_s_mean", "ride_error_s_mean",
                      "wait_error_s_p95", "ride_error_s_p95", "changes", "max_queue"):
                if left.get(k) is not None and right.get(k) is not None:
                    pair["delta_" + k] = right[k] - left[k]
            pair.update({k[5:]: v for k, v in right.items() if k.startswith("pair_")})
        pairs.append(pair)
    if pairs:
        _save_csv(output / "comparisons.csv", pairs)

    counts = dict(Counter(r["status"] for r in rows))
    passed = [r for r in records.values() if r["status"] == "pass"]
    totals = {k: sum(r[k] for r in passed) for k in
              ("expected", "accepted", "served", "no_service", "am_new", "inserted", "changes", "ticks",
               "refusals", "continuous_overruns", "native_overruns", "tail_dropoffs", "inserted_beyond_wait")}
    summary = dict(outcomes=counts, passed_only=totals, pairs=len(pairs),
                   comparable=sum(p["both_pass"] for p in pairs))
    with (output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    lines = ["# Manhattan 功能验收", "",
             f"共 {len(cases)} 个任务，通过 {len(passed)} 个，待复核 {counts.get('review', 0)} 个，"
             f"异常 {counts.get('error', 0)} 个。", "",
             f"仅通过的任务合计 {totals['expected']:,} 条场景请求，准入 {totals['accepted']:,} 条，"
             f"完成 {totals['served']:,} 条。跨场景重复使用同日需求。", "",
             f"- 首报初拒 {totals['no_service']:,} 条，乘客拒绝 {totals['refusals']:,} 条。",
             f"- AM 直接分配 {totals['am_new']:,} 条，补插 {totals['inserted']:,} 条。"
             f"补插后实际等待超过原等待窗口的有 {totals['inserted_beyond_wait']:,} 条。",
             f"- 旧单改派 {totals['changes']:,} 次，尾程送达 {totals['tail_dropoffs']:,} 条。",
             f"- 按正式承诺的连续时限统计，超限 {totals['continuous_overruns']:,} 条。"
             f"按原生整秒时限统计，超限 {totals['native_overruns']:,} 条。", "",
             "[逐场景统计](scenarios.csv) · [运行输入](inputs.json)"]
    if pairs:
        lines += ["", f"[单因素对照](comparisons.csv)共 {len(pairs)} 对，双方通过的有 {summary['comparable']} 对。"
                  "差值按变体减同日基准。请求采样比例变化时，请求集合也会变化。"]
    lines += ["", "## 需要复核的场景", "", *(notes or ["未发现检查失败。"])]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    return summary
