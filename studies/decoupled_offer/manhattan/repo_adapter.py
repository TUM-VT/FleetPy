"""Launcher adapter for a paired subset of the Manhattan collection study."""
import json
from hashlib import sha256
from time import perf_counter
from unittest.mock import patch

import numpy as np

from studies.decoupled_offer import run_collection
from studies.decoupled_offer.manhattan import search_adapter
from studies.decoupled_offer.stage2_metrics import Stage2Metrics


def run(job, output, report):
    """Reuse the search checks and collect additional timing only for paired cases."""
    record = run_collection.record_simulation
    stats = {}

    def measure(sim, *args, **kwargs):
        vehicles = list(sim.sim_vehicles.values())
        initial = [(v.vid, v.pos, v.soc) for v in vehicles]
        stats["initial_sha256"] = sha256(repr(initial).encode()).hexdigest()
        advance = sim.update_sim_state_fleets
        step = sim.step
        am = sim.operators[0].RPBO_Module
        times = []
        timeouts = []

        def advance_fleet(last_time, next_time, *a, **kw):
            result = advance(last_time, next_time, *a, **kw)
            if next_time == sim.end_time:
                stats["day_km"] = sum(v.cumulative_distance + v.cl_driven_distance for v in vehicles) / 1000
            return result

        def timed_step(t, *a, **kw):
            previous = getattr(am, "opt_stats", None)
            start = perf_counter()
            result = step(t, *a, **kw)
            times.append(perf_counter() - start)
            solve = getattr(am, "opt_stats", None)
            if solve and solve is not previous and solve[0] == 9:  # Gurobi TIME_LIMIT
                timeouts.append(t)
            return result

        with patch.object(sim, "update_sim_state_fleets", advance_fleet), patch.object(sim, "step", timed_step):
            if job["paired"]:
                with Stage2Metrics(sim) as metrics:
                    result = record(sim, *args, **kwargs)
                stats["phases"] = metrics.summary()
            else:
                result = record(sim, *args, **kwargs)
        if "day_km" not in stats or len(times) != sim.end_time // sim.time_step:
            raise ValueError("Missing daily distance or incomplete steps")
        stats.update(step_mean_s=float(np.mean(times)), step_p95_s=float(np.percentile(times, 95)),
                     step_p99_s=float(np.percentile(times, 99)), step_max_s=max(times),
                     slow_steps=sum(s > sim.time_step for s in times), am_solver_timeouts=len(timeouts),
                     timeout_times=timeouts)
        return result

    with patch.object(run_collection, "record_simulation", measure):
        search_adapter.run(job, output, report)
    with (output / "timing.json").open("x") as stream:
        json.dump(stats, stream, indent=2, allow_nan=False)
