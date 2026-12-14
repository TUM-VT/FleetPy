"""The vaas repo's AVaS recorder inside this co-simulation (vaas docs/24_cosim_recorder_hook.md).

Off unless the scenario sets ``avas_recorder_root`` (the vaas repo root), so every run without it
behaves exactly as before. When on, the fleet's vehicles (``fp_``) are the only AV observers; the
recorder writes a thesis day run's files into ``avas_run_dir`` (default
``<root>/runs/e2e_cosim/<scenario_name>``), with the recording settings of ``avas_recorder_config``
(default ``<root>/configs/operation/cosim_recorder.yaml``). ``avas_idle_observers`` adds idle fleet vehicles as
observers at their node (vaas docs/20 section 3). ``avas_closed_loop`` writes ``tt_<T>.csv`` from the
recording into ``<run dir>/tt`` just before each 300-s load and routes on it; every ``avas_table_<name>``
parameter goes to the table writer as ``<name>`` (the run's day, fleet size and side-road profile).

Kept free of FleetPy imports, as sumocfg_utils.py, so it can be tested on its own.
"""
import importlib
import os

PARAM_ROOT = "avas_recorder_root"
PARAM_RUN_DIR = "avas_run_dir"
PARAM_CONFIG = "avas_recorder_config"
PARAM_IDLE = "avas_idle_observers"
PARAM_LOOP = "avas_closed_loop"
PARAM_TABLE = "avas_table_"      # prefix: avas_table_<name> = <value> goes to write_tt_bin as <name>="<value>"
FLEET_PREFIX = "fp_"


def _set(params, key):
    v = params.get(key)
    if v is None or (isinstance(v, float) and v != v):
        return None
    s = str(v).strip()
    return None if not s or s.lower() in ("nan", "none") else s


def _flag(params, key):
    s = _set(params, key)
    return s is not None and s.lower() in ("1", "true", "yes")


def import_vaas(root, module):
    """Import ``src.<module>`` from the vaas repo inside FleetPy's process. Both repos name their
    package ``src`` (and both have ``src/simulation``), so the vaas folders join FleetPy's package
    paths; no module name is shared between the two."""
    import src
    import src.simulation
    for pkg, sub in ((src, "src"), (src.simulation, os.path.join("src", "simulation"))):
        path = os.path.join(root, sub)
        if path not in list(pkg.__path__):
            pkg.__path__.append(path)
    return importlib.import_module(f"src.{module}")


class AvasHook:
    def __init__(self, root, run_dir, start_time, idle, closed_loop, config=None, table_options=None):
        self.root, self.run_dir, self.config = root, run_dir, config
        self.start_time, self.idle, self.closed_loop = int(start_time), idle, closed_loop
        self.table_options = dict(table_options or {})
        self.table_dir = os.path.join(run_dir, "tt")
        self.cr = import_vaas(root, "simulation.cosim_recorder")
        self.rec = None

    @classmethod
    def from_parameters(cls, params, scenario_name, start_time):
        root = _set(params, PARAM_ROOT)
        if root is None:
            return None
        run_dir = _set(params, PARAM_RUN_DIR) or os.path.join(root, "runs", "e2e_cosim", scenario_name)
        options = {str(k)[len(PARAM_TABLE):]: _set(params, k) for k in params if str(k).startswith(PARAM_TABLE)}
        hook = cls(root, run_dir, start_time, _flag(params, PARAM_IDLE), _flag(params, PARAM_LOOP),
                   config=_set(params, PARAM_CONFIG),
                   table_options={k: v for k, v in options.items() if v is not None})
        if hook.closed_loop:
            os.makedirs(hook.table_dir, exist_ok=True)
        return hook

    def additional_files(self):
        """For SUMO's -a list: the lane and edge dumps of a thesis day run."""
        return [self.cr.sumo_additional(self.run_dir)]

    def sumo_args(self):
        return self.cr.sumo_args(self.run_dir)

    def start(self, traci, server):
        """After SUMO started and the network translation is set up, before the first step. The
        recorder starts one perception step before the window, so each 5-min bin closes at a
        travel-time load time T (start + k * 300 s)."""
        self.traci, self.server = traci, server
        self.rec = self.cr.CosimRecorder(self.run_dir, conn=traci, start_time=self.start_time - 5,
                                         config=self.config or self.cr.DEFAULT_CONFIG,
                                         observer_prefix=FLEET_PREFIX, idle_observers=self.idle)

    def step(self):
        """Every loop pass, right before traci.simulationStep() (the state at time t, as run.py)."""
        idle = None
        if self.idle:
            idle = self.cr.fleet_idle_positions(self.server.fp_sim_env.sim_vehicles,
                                                self.server.g_fs_node_to_sumo_junction, self.traci)
        self.rec.step(idle=idle)

    def write_table(self, sim_time):
        """tt_<T>.csv in table_dir from everything recorded up to T, just before FleetPy loads it.
        The estimation (and prediction) that turns a snapshot into the table is vaas code,
        src/operation/online_tables.write_tt_bin, with the scenario's avas_table_* options."""
        tables = import_vaas(self.root, "operation.online_tables")
        tables.write_tt_bin(self.rec.snapshot(sim_time), int(sim_time), self.table_dir, **self.table_options)

    def finish(self, statistics_xml=None):
        """After traci.close(): the pickles, recorder_meta.json and a copy of statistics.xml."""
        self.rec.save(statistics_xml=statistics_xml)
        self.rec.close()
