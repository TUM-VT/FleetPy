"""Cumulative timings for one single-threaded Stage 1 replay or Stage 2 run.

Use a fresh worker process for each run. RSS is the process high-water mark
since startup, including setup before the timed context. Two class methods
are temporarily wrapped, so simulations must not overlap in the same worker.
"""

from contextlib import ExitStack
import resource
import sys
from time import perf_counter_ns

from src.fleetctrl.RidePoolingBatchOptimizationFleetControlBase import RidePoolingBatchOptimizationFleetControlBase
from src.fleetctrl.planning.VehiclePlan import VehiclePlan


def _peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class Stage2Metrics:
    """Sample summary() after any completed step or after leaving the context.

    All timings are inclusive. The following phases overlap only with their
    children, and the elapsed wall clock also includes uninstrumented work.

    * snapshot measures observe(), including validation of the initial state.
      The optional pre-AM consistency comparison is outside this phase.
    * offer covers preparation through collection and broker validation, before
      passenger choice. It includes preview, which includes preview_search.
    * am includes am_solve, installation and the native batch cleanup.
    * insertion sums relaxation, insertion_search and commit. Retries count
      as searches. Each completed insertion has one commit.
    * Both searches include VehiclePlan.copy() time. A work copy comes from
      a live plan. A candidate copy contains the trial rider. A private copy
      is an extra working copy made by the fallback search. Copies outside
      these searches, including those in AM, are excluded.
    """

    _phases = (
        "snapshot", "offer", "preview", "am", "am_solve", "insertion_relax", "insertion_commit",
        "preview_search", "preview_work_copy", "preview_candidate_copy", "preview_private_copy",
        "insertion_search", "insertion_work_copy", "insertion_candidate_copy", "insertion_private_copy",
    )

    def __init__(self, sim):
        self._controller, = sim.operators
        self._broker = sim.broker
        self._calls = dict.fromkeys(self._phases, 0)
        self._ns = dict.fromkeys(self._phases, 0)
        self._start = self._end = self._peak = None

    def _record(self, phase, elapsed_ns):
        self._ns[phase] += elapsed_ns
        self._calls[phase] += 1

    @staticmethod
    def _replace(stack, owner, name, wrapper):
        # Restore inherited methods by deleting the instance override. Keep
        # any existing instance-level hooks installed by the study runner.
        if name in vars(owner):
            stack.callback(setattr, owner, name, vars(owner)[name])
        else:
            stack.callback(delattr, owner, name)
        setattr(owner, name, wrapper)

    def _time(self, stack, owner, name, phase):
        method = getattr(owner, name)

        def timed(*args, **kwargs):
            start = perf_counter_ns()
            try:
                return method(*args, **kwargs)
            finally:
                self._record(phase, perf_counter_ns() - start)

        self._replace(stack, owner, name, timed)

    def _track_searches(self, stack):
        ctrl = self._controller
        find = ctrl._find_insertion
        copy = VehiclePlan.copy
        phase = rid = None

        def search(simulation_time, trial):
            nonlocal phase, rid
            phase = "preview" if ctrl._previewing else "insertion"
            rid = trial.get_rid_struct()
            start = perf_counter_ns()
            try:
                return find(simulation_time, trial)
            finally:
                self._record(phase + "_search", perf_counter_ns() - start)
                phase = rid = None

        def copy_plan(plan):
            if phase is None:
                return copy(plan)
            if ctrl.veh_plans.get(plan.vid) is plan:
                kind = "_work_copy"
            elif rid in plan.pax_info:
                kind = "_candidate_copy"
            else:
                kind = "_private_copy"
            key = phase + kind
            start = perf_counter_ns()
            try:
                return copy(plan)
            finally:
                self._record(key, perf_counter_ns() - start)

        self._replace(stack, ctrl, "_find_insertion", search)
        self._replace(stack, VehiclePlan, "copy", copy_plan)

    def __enter__(self):
        if self._start is not None:
            raise RuntimeError("Use a new Stage2Metrics context for each run")
        ctrl = self._controller
        with ExitStack() as stack:
            self._time(stack, ctrl.fleet_state_observer, "observe", "snapshot")
            if hasattr(self._broker, "_initial_offers"):
                self._time(stack, self._broker, "_initial_offers", "offer")
            self._time(stack, ctrl, "preview_insertion", "preview")
            # The controller invokes this implementation via super().
            self._time(stack, RidePoolingBatchOptimizationFleetControlBase, "_call_time_trigger_request_batch", "am")
            self._time(stack, ctrl.RPBO_Module, "compute_new_vehicle_assignments", "am_solve")
            self._time(stack, ctrl, "_relax_request_constraints", "insertion_relax")
            self._time(stack, ctrl, "_commit_insertion", "insertion_commit")
            self._track_searches(stack)
            self._stack = stack.pop_all()
        self._start = perf_counter_ns()
        return self

    def __exit__(self, *exc):
        self._end = perf_counter_ns()
        self._stack.close()
        self._peak = _peak_rss_bytes()

    def summary(self):
        """Return a detached cumulative sample. Seconds and calls can be differenced across batches."""
        if self._start is None:
            raise RuntimeError("Enter the metrics context before sampling")
        end = self._end if self._end is not None else perf_counter_ns()
        peak = self._peak if self._peak is not None else _peak_rss_bytes()
        sample = dict(elapsed_s=(end - self._start) / 1e9, process_peak_rss_bytes=peak)
        for phase in self._phases:
            sample[phase + "_s"] = self._ns[phase] / 1e9
            sample[phase + "_calls"] = self._calls[phase]
        sample["insertion_s"] = sum(self._ns["insertion_" + name] for name in ("relax", "search", "commit")) / 1e9
        sample["insertion_calls"] = self._calls["insertion_commit"]
        return sample
