"""Audit phase-one collections, match requests, and report only internal comparisons."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from studies.decoupled_offer.manhattan import repo_phase1, search_adapter
from studies.decoupled_offer.manhattan.repo_passengers import passenger_metrics, paired_metrics
from studies.decoupled_offer.manhattan.repo_vehicle import vehicle_metrics


def daily(job, root):
    output = root / job["scenario_name"]
    row = search_adapter.verify_result(job, output)
    directory = output / "run"
    timing = json.loads((output / "timing.json").read_text())
    phases = timing.pop("phases", {})
    if bool(phases) != job["paired"]:
        raise ValueError(f"Incorrect timing coverage for {output}")
    timing.pop("timeout_times")
    row.update(timing)
    for k in ("offer_s", "preview_s", "am_solve_s", "insertion_s"):
        row[k] = phases.get(k)
    row.update(passenger_metrics(directory))
    enabled = job["arm"] == "ON"
    row.update(vehicle_metrics(directory, job["fleet"], job["end_time"], enabled))
    if (row["repo_triggers"] != (len(range(0, job["end_time"], repo_phase1.INTERVAL)) if enabled else 0)
            or row["total_km"] + 1e-5 < row["day_km"] or row["enquiries"] != job["expected_requests"]):
        raise ValueError(f"Inconsistent daily metrics for {output}")
    row.update(service_pct=row["service_rate"] * 100, tail_km=max(row["total_km"] - row["day_km"], 0),
               empty_pct=100 * row["empty_km"] / row["total_km"],
               km_per_trip=row["total_km"] / row["completed"],
               trips_per_vehicle_hour=row["completed"] / (job["fleet"] * job["end_time"] / 3600))
    return row


def compare(rows, root):
    by_name = {r["scenario_name"]: r for r in rows}
    keys = ("service_pct", "utilization_pct", "occupied_route_pct", "completed",
            "wait_mae_s", "ride_mae_s", "wait_mean_s", "ride_mean_s", "wait_p95_s", "ride_p95_s",
            "total_km", "day_km", "empty_km", "km_per_trip", "wall_s", "cpu_s", "peak_rss_kib",
            "step_p95_s", "offer_s", "am_solve_s", "insertion_s", "repo_compute_s", "am_solver_timeouts")
    for off in rows:
        if off["arm"] != "OFF":
            continue
        name = off["scenario_name"][:-4]
        on = by_name[name + "_ON"]
        if off["initial_sha256"] != on["initial_sha256"]:
            raise ValueError(f"Initial fleet mismatch for {name}")
        pair = dict(scenario=name)
        pair.update(paired_metrics(root / (name + "_OFF") / "run", root / (name + "_ON") / "run"))
        for k in keys:
            pair["off_" + k] = off[k]
            pair["on_" + k] = on[k]
            pair["delta_" + k] = on[k] - off[k]
        gain = pair["delta_completed"]
        if gain != pair["gained_service"] - pair["lost_service"]:
            raise ValueError(f"Net completed mismatch for {name}")
        pair["km_per_extra_trip"] = pair["delta_total_km"] / gain if gain > 0 else None
        pair["wall_change_pct"] = 100 * (on["wall_s"] / off["wall_s"] - 1)
        yield pair


def designs(rows):
    """Average days equally and compute the service and utilization frontier within each scale."""
    groups = {}
    for r in rows:
        if r["arm"] == "ON":
            groups.setdefault(r["design_id"], []).append(r)
    result = []
    for name, days in sorted(groups.items()):
        if sorted(r["demand_date"] for r in days) != list(repo_phase1.search.DATES):
            raise ValueError(f"Incomplete design {name}")
        row = {k: days[0][k] for k in ("design_id", "sample_pct", "fleet", "wait", "detour")}
        for k in ("service_pct", "utilization_pct", "vrh", "occupied_route_pct", "trips_per_vehicle_hour",
                  "wait_mean_s", "ride_mean_s", "wait_p95_s", "ride_p95_s", "wait_mae_s", "ride_mae_s",
                  "wait_bias_s", "ride_bias_s", "wait_ge60_per_1000", "ride_ge120_per_1000",
                  "total_km", "repo_km", "empty_pct", "km_per_trip", "repo_started", "repo_interrupted",
                  "wall_s", "cpu_s", "step_p95_s", "peak_rss_kib", "am_solver_timeouts"):
            row[k] = mean(d[k] for d in days)
        row["min_service_pct"] = min(d["service_pct"] for d in days)
        row["total_completed"] = sum(d["completed"] for d in days)
        result.append(row)
    for r in result:
        def dominates(other):
            a, b = other["service_pct"], other["utilization_pct"]
            return (r["sample_pct"] == other["sample_pct"] and a >= r["service_pct"]
                    and b >= r["utilization_pct"] and (a > r["service_pct"] or b > r["utilization_pct"]))
        r["frontier"] = not any(map(dominates, result))
    return result


def report(rows, pairs, configs):
    lines = ["# Manhattan 第一阶段", "",
             f"已核验 {len(rows)} 场，含 {len(pairs)} 对开关对照。共 {sum(r['enquiries'] for r in rows):,} 次场景询价。",
             "", "## 调位开关配对", "", "差值按 ON 减 OFF 计算。乘客时间仅比较共同完单，首报 MAE 按各自完单统计。",
             "", "|场景|服务率变化 pp|利用率变化 pp|新增 / 流失|等待变化 s|乘车变化 s|等待 / 乘车 MAE 变化 s|里程变化 km|耗时变化 %|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in pairs:
        lines.append(f"|{p['scenario']}|{p['delta_service_pct']:+.2f}|{p['delta_utilization_pct']:+.2f}|"
                     f"{p['gained_service']} / {p['lost_service']}|{p['matched_delta_wait_s']:+.2f}|"
                     f"{p['matched_delta_ride_s']:+.2f}|{p['delta_wait_mae_s']:+.2f} / {p['delta_ride_mae_s']:+.2f}|"
                     f"{p['delta_total_km']:+.1f}|{p['wall_change_pct']:+.1f}|")
    lines += ["", "## 开启调位后的候选配置", "",
              "按需求比例分别保留服务率和有效利用率的 Pareto 前沿。三日等权，最低单日服务率单列。"
              "利用率只计日内接客、载客与上下客，里程包含尾程。两组服务约束同时改变等待和绕行，不能拆分单因素效果。",
              "", "|配置|服务率 %|最低日 %|利用率 %|载客行驶占比 %|等待 / 乘车 s|等待 / 乘车 MAE s|公里/单|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in configs:
        if r["frontier"]:
            lines.append(f"|{r['design_id']}|{r['service_pct']:.2f}|{r['min_service_pct']:.2f}|"
                         f"{r['utilization_pct']:.2f}|{r['occupied_route_pct']:.2f}|"
                         f"{r['wait_mean_s']:.1f} / {r['ride_mean_s']:.1f}|"
                         f"{r['wait_mae_s']:.1f} / {r['ride_mae_s']:.1f}|{r['km_per_trip']:.2f}|")
    lines += ["", "## 计算成本", "",
              f"累计 {sum(r['wall_s'] for r in rows)/3600:.1f} worker 小时，"
              f"{sum(r['slow_steps'] for r in rows)} 个批次超过 30 秒，"
              f"AM 求解器报告 {sum(r['am_solver_timeouts'] for r in rows)} 次超时。此项不含单车建树截断。",
              "各配对仅运行一次，阶段计时含嵌套区间，不能相加。队列并行运行时的耗时变化仅作参考。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    root = base / "mh168/results"
    jobs = [json.loads(line) for line in (base / "prepared/jobs.jsonl").read_text().splitlines()]
    repo_phase1.validate(jobs)
    if {j["end_time"] for j in jobs} != {86400} or set(root.iterdir()) != {root / j["scenario_name"] for j in jobs}:
        raise ValueError("Expected the complete full-day phase-one cohort")
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(daily, jobs, [root] * len(jobs)))
    pairs, configs = list(compare(rows, root)), designs(rows)
    if len(pairs) != 6 or len(configs) != 54 or len({r["run_id"] for r in rows}) != 168:
        raise ValueError("Incomplete or duplicated result set")
    with TemporaryDirectory(dir=base) as tmp:
        out = Path(tmp) / "summary"
        out.mkdir()
        for name, data in (("daily", rows), ("pairs", pairs), ("designs", configs)):
            with (out / (name + ".csv")).open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        (out / "REPORT.md").write_text(report(rows, pairs, configs))
        out.rename(base / "summary")
    print("Verified 168 full days, six pairs and 54 designs", flush=True)


if __name__ == "__main__":
    main()
