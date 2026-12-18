"""Small, deterministic demand files with real FleetPy network and vehicle updates."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from src.DecoupledOfferSimulation import DecoupledOfferSimulation
from src.misc.config import ConstantConfig, ScenarioConfig
from src.misc.globals import G_DIR_DEMAND, G_DIR_OUTPUT
from studies.decoupled_offer.run_stage1 import BatchHarness, SCENARIOS

DEMAND = Path(__file__).parent / "scenarios"


class FixtureSimulation(DecoupledOfferSimulation):
    """Only override paths and starting nodes. Inherit the production step and drain."""

    load_initial_state = BatchHarness.load_initial_state

    def __init__(self, params, nodes, source, output):
        self.initial_nodes = tuple(nodes)
        self.source = source
        self.output = output
        super().__init__(params)

    def get_directory_dict(self, params, operators):
        directories = super().get_directory_dict(params, operators)
        directories[G_DIR_DEMAND] = str(self.source.parent)
        if self.output is not None:
            directories[G_DIR_OUTPUT] = str(self.output)
        return directories


def make_sim(rows=None, *, nodes=(0,), vehicle_type="single_user_vehtype", start=0, end=120,
             step=60, verify=True, output=None, **overrides):
    """Load a concrete CSV, or turn a sequence of (time, origin, destination, id) into one."""
    if rows is None:
        rows = SCENARIOS / "requests.csv"
    if not isinstance(rows, (str, Path)):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trips.csv"
            with path.open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("rq_time", "start", "end", "request_id"))
                writer.writerows(rows)
            # Demand reads the entire file during simulation construction.
            return make_sim(path, nodes=nodes, vehicle_type=vehicle_type, start=start, end=end,
                            step=step, verify=verify, output=output, **overrides)
    source = Path(rows).resolve(strict=True)
    params = ConstantConfig(str(SCENARIOS / "constant_config_stage2.csv"))
    params.update(ScenarioConfig(str(SCENARIOS / "stage2.csv"))[0])
    params.update(study_name="decoupled_offer", scenario_name=source.stem, rq_file=source.name,
                  start_time=start, end_time=end, time_step=step, op_reoptimisation_timestep=step,
                  op_fleet_composition={vehicle_type: len(nodes)}, n_cpu_per_sim=1, log_level="warning",
                  verify_fleet_state_consistency=verify, evaluate=0)
    params.update(overrides)
    params["skip_file_writing"] = int(output is None)
    if output is not None:
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=False)
    return FixtureSimulation(params, nodes, source, output)
