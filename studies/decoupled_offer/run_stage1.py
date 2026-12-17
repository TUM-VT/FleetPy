"""Drive the Stage 1 controller with pre-admitted IDs and actual FleetPy vehicle movement."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from src.BatchOfferSimulation import BatchOfferSimulation
from src.misc.config import ConstantConfig, ScenarioConfig
from src.misc.globals import (
    G_DIR_DEMAND, G_RQ_FILE, G_V_INIT_NODE, G_V_INIT_SOC, G_V_INIT_TIME, G_VERIFY_FLEET_STATE_CONSISTENCY,
)
from src.observer.fleet_state.validation import FleetStateConsistencyError, validate_fleet_check

SCENARIOS = Path(__file__).parent / "scenarios"


class BatchHarness(BatchOfferSimulation):
    """Controller test fixture only. No App offer generation or post-AM re-quoting."""

    def __init__(self, vehicles=(0,), **overrides):
        """Use one initial node per vehicle, in vehicle ID order.

        The pooling example supplies the defaults. The Stage 1 scenario selects
        the controller and insertion policy. Explicit test overrides take precedence.
        """
        params = ConstantConfig(str(ROOT / "studies/example_study/scenarios/constant_config_pool.csv"))
        params.update(ScenarioConfig(str(SCENARIOS / "stage1.csv"))[0])
        params.update(study_name="decoupled_offer", n_cpu_per_sim=1, skip_file_writing=1, evaluate=0)
        if len(vehicles) != 1:
            params["op_fleet_composition"] = {"single_user_vehtype": len(vehicles)}
        params.update(overrides)
        self.initial_nodes = vehicles
        super().__init__(params)
        self.controller = self.operators[0]
        self.requests = {}
        self.snapshot = None

    def check_sim_env_spec_inputs(self, scenario_parameters):
        """Keep the fixture's JSON report independent of FleetPy's standard results directory."""
        if not scenario_parameters["skip_file_writing"]:
            raise ValueError("The controller fixture runs without FleetPy's standard simulation outputs")

    @staticmethod
    def get_directory_dict(scenario_parameters, list_operator_dicts):
        """Resolve the small local fixture alongside the scenario and keep the usual path for example demand."""
        dirs = BatchOfferSimulation.get_directory_dict(scenario_parameters, list_operator_dicts)
        if scenario_parameters[G_RQ_FILE] == "requests.csv":
            dirs[G_DIR_DEMAND] = str(SCENARIOS)
        return dirs

    def load_initial_state(self):
        """Start every vehicle fully charged at its prescribed node for repeatable comparisons."""
        for vid, node in enumerate(self.initial_nodes):
            state = {G_V_INIT_NODE: node, G_V_INIT_SOC: 1.0, G_V_INIT_TIME: self.start_time}
            self.sim_vehicles[0, vid].set_initial_state(self.operators[0], self.routing_engine, state, self.start_time)

    def step(self, sim_time, admitted=(1, 2, 3), before_am=None):
        """Advance the fleet, process this batch and confirm its assigned requests.

        Intersect the supplied admission list with this step's arrivals.
        Existing commitments stay with the controller.
        """
        self.update_sim_state_fleets(sim_time - self.time_step, sim_time)
        if self.routing_engine.update_network(sim_time):
            self.broker.inform_network_travel_time_update(sim_time)
        new = dict(self.demand.get_new_travelers(sim_time))
        self.requests.update(new)
        ids = tuple(rid for rid in admitted if rid in new)

        def admit(snapshot):
            """Register new requests after observation and before Alonso-Mora (AM) optimization."""
            self.snapshot = snapshot
            for rid in ids:
                self.broker.inform_request(rid, new[rid], sim_time)
            # Tests can inspect or perturb state here, just before the optional
            # consistency check compares the snapshot with the live fleet.
            if before_am is not None:
                before_am(snapshot)
            return ids

        self.controller.time_trigger(sim_time, admit)
        # AM and all same-batch insertions have finished. Waiting now means
        # waiting for a vehicle to arrive. Excluded IDs leave the demand database.
        for rid, rq in new.items():
            del self.demand.undecided_rq[rid]
            if rid in ids:
                self.broker.inform_user_booking(rid, rq, sim_time, 0)
                self.demand.waiting_rq[rid] = rq
            else:
                del self.demand.rq_db[rid]
        return self.controller.last_batch


def _fleet_check_summary(checks, enabled, failed=False):
    """Count attempted steps, including the failing step when verification aborts."""
    return dict(steps=len(checks) + int(failed), verify_fleet_state_consistency=enabled,
                fleet_checks_passed=sum(check["status"] == "passed" for check in checks),
                fleet_checks_skipped=sum(check["status"] == "skipped" for check in checks),
                fleet_checks_failed=int(failed))


def run(example=False, **overrides):
    """Trace real AM decisions and vehicle events, with admission supplied by the fixture."""
    if example:
        # Initial nodes from Stage 0. Pre-admit every trip to isolate dispatch under load.
        sim = BatchHarness(vehicles=(2977, 2981, 2992, 2978, 2982), rq_file="example_100.csv",
                           op_fleet_composition={"default_vehtype": 5}, **overrides)
        admitted = tuple(range(100))
    else:
        # Three simultaneous trips compete for one seat. The fourth request
        # exercises exclusion before dispatch and must receive no service.
        sim = BatchHarness(**overrides)
        admitted = (1, 2, 3)
    ctrl = sim.controller
    verify = ctrl.verify_fleet_state_consistency
    batches = []
    fleet_checks = []
    deadlines = {}
    next_checked = set()
    # Allow vehicles to finish after the demand horizon. A stalled fixture must fail.
    for t in range(0, sim.end_time + 3600, sim.time_step):
        try:
            result = sim.step(t, admitted=admitted)
            check = ctrl.last_fleet_check
            # Match diagnostics to this decision. A skipped check has no digests
            # and must never increase the count of verified batches.
            validate_fleet_check(check, verify, result.snapshot_id)
        except FleetStateConsistencyError as error:
            # Preserve the original exception for callers. The CLI writes the
            # completed checks and the failing snapshot even if AM never ran.
            error.stage1_report = dict(
                status="failed", summary=_fleet_check_summary(fleet_checks, verify, failed=True),
                fleet_checks=fleet_checks,
                error=dict(time=t, snapshot_id=error.snapshot_id, message=str(error)))
            raise
        if not example and t == 0:
            # The return trip exceeds the first pickup window. This fixture
            # therefore exercises two consecutive insertions into the same plan.
            if (set(result.admitted) != {1, 2, 3} or len(result.am_assignments) != 1
                    or len(result.insertions) != 2):
                raise RuntimeError(f"Expected one AM assignment and two insertions, got {result}")
        # Check previous insertions in the AM solution itself. Re-inserting a
        # lost commitment later in this batch would hide the original loss.
        for rid, (limit, inserted_at) in deadlines.items():
            if sim.requests[rid].do_time is None:
                if rid not in result.am_assignments or ctrl.rq_dict[rid].t_pu_latest != limit:
                    raise RuntimeError(f"Lost assignment or changed deadline for {rid} at {t}")
                if t == inserted_at + sim.time_step:
                    next_checked.add(rid)
        for item in result.insertions:
            if item.rid in deadlines or item.rid not in result.admitted:
                raise RuntimeError(f"Unexpected reinsertion at {t}: {item}")
            deadlines[item.rid] = (item.pickup_deadline, t)
        # Record each plan before the next vehicle update can change its times.
        # Store verification data separately so dispatch can be compared across modes.
        fleet_checks.append(asdict(check))
        batches.append(dict(time=t, **asdict(result), plans={
            rid: dict(vehicle=vid, pickup=float(ctrl.veh_plans[vid].pax_info[rid][0]),
                      deadline=float(ctrl.rq_dict[rid].t_pu_latest),
                      max_ride=float(ctrl.rq_dict[rid].max_trip_time))
            for rid, vid in result.assignments.items()}))
        if not sim.demand.future_requests and not ctrl.rq_dict:
            break
    service = {rid: [rq.pu_time, rq.do_time] for rid, rq in sim.requests.items()}
    served = {rid for rid, (pu, do) in service.items() if pu is not None and do is not None}
    if ctrl.rq_dict or served != set(admitted) or sum(len(b["admitted"]) for b in batches) != len(admitted):
        raise RuntimeError(f"Incomplete or unexpected service: {service}")
    # Use the final limits committed in each request's first batch, including
    # any revised pickup deadline. Compare them with actual passenger events.
    limits = {rid: batch["plans"][rid] for batch in batches for rid in batch["admitted"]}
    late = [rid for rid, plan in limits.items() if service[rid][0] > plan["deadline"] + 1e-6]
    overtime = [rid for rid, plan in limits.items() if service[rid][1] - service[rid][0] > plan["max_ride"] + 1e-6]
    # FleetPy rounds stop windows and may retain a delayed commitment after
    # a network update. Count deviations from the original timestamps without
    # discarding the completed service or changing the stored limits.
    summary = _fleet_check_summary(fleet_checks, verify)
    summary.update(admitted=len(limits), served=len(served), insertions=len(deadlines),
                   protected_in_next_batch=len(next_checked), late_pickups=len(late), long_rides=len(overtime))
    return dict(summary=summary, policy=ctrl.relaxation, initial_nodes=sim.initial_nodes,
                batches=batches, fleet_checks=fleet_checks, service=service)


def main(argv=None):
    """Write one new report and return a nonzero exit code for a failed consistency check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--example", action="store_true", help="Pre-admit all 100 trips from example_pool")
    parser.add_argument("--verify-fleet-state-consistency", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the scenario's pre-AM fleet verification setting")
    args = parser.parse_args(argv)
    output = args.output
    if output.exists():
        parser.error(f"Report already exists: {output}")
    # An omitted flag leaves the scenario setting intact, including its default.
    overrides = {}
    if args.verify_fleet_state_consistency is not None:
        overrides[G_VERIFY_FLEET_STATE_CONSISTENCY] = args.verify_fleet_state_consistency
    try:
        report = run(example=args.example, **overrides)
    except FleetStateConsistencyError as error:
        report = error.stage1_report
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with output.open("x") as f:
        f.write(payload + "\n")
    if report.get("status") == "failed":
        print(f"{report['error']['message']}, report={output}", file=sys.stderr)
        return 1
    print(f"{report['summary']}, report={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
