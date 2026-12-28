"""Observe the production booking and dispatch path without copying fleets per quote."""
from contextlib import ExitStack
import csv
import json
from pathlib import Path
from unittest.mock import patch

from src.DecoupledOfferSimulation import DecoupledOfferSimulation
from src.demand.TravelerModels import BasicRequest
from src.misc.globals import G_DIR_NETWORK, G_DIR_DEMAND, G_DIR_OUTPUT


class ManhattanSimulation(DecoupledOfferSimulation):
    """Read the sibling ML inputs and isolate all output in a fresh directory."""

    def __init__(self, case, directory):
        self.case = case
        self.directory = directory
        super().__init__(case["params"].copy())

    def get_directory_dict(self, params, operators):
        paths = super().get_directory_dict(params, operators)
        paths[G_DIR_NETWORK] = self.case["network_dir"]
        paths[G_DIR_DEMAND] = self.case["demand_dir"]
        paths[G_DIR_OUTPUT] = str(self.directory / "standard")
        if Path(paths[G_DIR_OUTPUT]).exists():
            raise FileExistsError(paths[G_DIR_OUTPUT])
        return paths

    def _load_demand_module(self):
        # The source contains one constant multiplier. Set it before any OD queries.
        if self.routing_engine.travel_time_file_infos:
            raise ValueError("A time-varying routing network was loaded")
        self.routing_engine._current_tt_factor = self.case["factor"]
        super()._load_demand_module()

    def evaluate(self):
        # The offline pool performs standard evaluation after these workers exit.
        pass


def _write(stream, row):
    stream.write(json.dumps(row, allow_nan=False, default=lambda v: v.item(), separators=(",", ":")) + "\n")


def _limits(prq):
    return prq.t_pu_latest, prq.max_trip_time, prq.t_do_latest


def _events(plan, vehicle):
    planned = [(s.pos, s.get_list_boarding_rids(), s.get_list_alighting_rids())
               for s in plan.list_plan_stops if s.get_list_boarding_rids() or s.get_list_alighting_rids()]
    actual = [(leg.destination_pos, [p.get_rid_struct() for p in leg.rq_dict.get(1, [])],
               [p.get_rid_struct() for p in leg.rq_dict.get(-1, [])]) for leg in vehicle.assigned_route
              if leg.rq_dict.get(1) or leg.rq_dict.get(-1)]
    return planned, actual


class Trace:
    """Keep only one batch and the outstanding commitments in memory."""

    def __init__(self, sim, output, progress, stack):
        self.sim, self.progress = sim, progress
        self.ctrl, = sim.operators
        self.am = self.ctrl.RPBO_Module
        self.batch = None
        self.step_count = self.processed = self.tail = 0
        self.previous = {}
        self.bounds = {}
        self.errors = 0
        self.active_stage = "initialization"
        self.last_time = None
        self.output = output

        def stream(name):
            return stack.enter_context((output / name).open("x", encoding="utf-8", newline=""))

        self.batches, self.issues = stream("batches.jsonl"), stream("issues.jsonl")
        self.offers_file = stream("offers.csv")
        self.offers = csv.writer(self.offers_file)
        self.offers.writerow(("time", "rid", "wait", "ride", "fare", "preview_vid", "choice", "am_vid",
                              "batch_vid", "inserted", "latest_pickup", "max_ride", "latest_dropoff"))
        vehicles = self.ctrl.sim_vehicles
        initial = csv.writer(stream("initial.csv"))
        initial.writerow(("vid", "type", "node", "soc"))
        for v in vehicles:
            initial.writerow((v.vid, v.veh_type, v.pos[0], v.soc))
        if (len(vehicles) != sim.case["fleet"] or self.ctrl.routing_engine is not sim.routing_engine
                or not self.ctrl.verify_fleet_state_consistency):
            raise RuntimeError("Unexpected fleet, router or verification setting")

    def issue(self, reason, **details):
        self.errors += 1
        if self.errors <= 200:
            _write(self.issues, dict(time=self.last_time, stage=self.active_stage, reason=reason, **details))

    def observe(self, original, *args, **kwargs):
        self.active_stage = "freeze"
        state = original(*args, **kwargs)
        self.batch["snapshots"] += 1
        self.old = set(state.active_plan_requests)
        if self.old != set(self.ctrl.rq_dict) or not self.old <= self.previous.keys():
            self.issue("Old commitments and the frozen state differ", old=sorted(self.old))
        return state

    def preview(self, original, t, snapshot, trial):
        self.active_stage = "preview"
        self.previews.append(trial.get_rid_struct())
        return original(t, snapshot, trial)

    def publication(self, original, *args, **kwargs):
        self.active_stage = "publication"
        replies = original(*args, **kwargs)
        for reply in replies:
            plan, offer = reply.vehicle_plan, reply.offer
            self.quotes[reply.rid_struct] = (offer.offered_waiting_time, offer.offered_driving_time,
                                             offer.fare, None if plan is None else plan.vid)
        return replies

    def receive(self, original, rq, *args, **kwargs):
        self.active_stage = "delivery"
        self.received.append(rq.rid)
        return original(rq, *args, **kwargs)

    def choose(self, original, rq, *args, **kwargs):
        self.active_stage = "choice"
        choice = original(rq, *args, **kwargs)
        self.choices.append((rq.rid, choice))
        return choice

    def register(self, original, rq, t):
        self.active_stage = "registration"
        if len(self.received) != len(self.quotes) or len(self.choices) != self.valid_count:
            self.issue("Registration before all decisions", rid=rq.rid)
        self.registered.append(rq.rid)
        return original(rq, t)

    @property
    def valid_count(self):
        return sum(q[0] is not None for q in self.quotes.values())

    def solve(self, original, *args, **kwargs):
        self.active_stage = "AM"
        self.batch["solves"] += 1
        decisions = self.sim.broker.last_decisions
        accepted = [r for r, choice in decisions.items() if choice == 0]
        if (self.previews != list(self.quotes) or self.received != list(self.quotes)
                or list(decisions) != self.received
                or self.choices != [(r, 0) for r, q in self.quotes.items() if q[0] is not None]
                or self.registered != accepted or accepted != [r for r, _ in self.choices]):
            self.issue("Preview, reply, choice or registration mismatch", preview=self.previews,
                       delivered=self.received, choices=self.choices, registered=self.registered)
        new = set(accepted)
        if (set(self.am.unassigned_requests) != new or set(self.am.new_requests) != new
                or set(self.ctrl.rq_dict) != self.old | new or set(self.am.active_requests) != self.old | new
                or any(self.am.active_requests.get(r) is not p for r, p in self.ctrl.rq_dict.items())
                or not new <= self.sim.demand.waiting_rq.keys() or self.sim.demand.undecided_rq):
            self.issue("AM membership differs from accepted bookings", admitted=accepted,
                       unassigned=list(self.am.unassigned_requests))
        self.batch.update(accepted=accepted, unassigned=list(self.am.unassigned_requests))
        return original(*args, **kwargs)

    def installed(self, original, required):
        self.active_stage = "installed"
        assigned = original(required)
        self.batch["installs"] += 1
        for v in self.ctrl.sim_vehicles:
            plan = self.ctrl.veh_plans[v.vid]
            if plan.list_plan_stops or v.assigned_route:
                expected, actual = _events(plan, v)
                if expected != actual:
                    self.issue("Joint stop order or node mismatch", vid=v.vid, expected=expected, actual=actual)
        return assigned

    def commit(self, original, trial, vid, plan):
        self.active_stage = "commit"
        rid = trial.get_rid_struct()
        latest = self.ctrl.rq_dict[rid].t_pu_latest
        # This study uses waiting:unlimited. Only a wider trial counts as a retry.
        self.levels[rid] = "unlimited_wait" if trial.t_pu_latest > latest else "original"
        result = original(trial, vid, plan)
        pu = plan.pax_info[rid][0]
        self.batch["commits"].append([rid, vid, pu])
        if (self.ctrl.rq_dict[rid].t_pu_latest != max(latest, pu) or vid not in self.am.external_assignments
                or vid not in self.am.rebuild_rtv):
            self.issue("Committed limit or AM rebuild flag missing", rid=rid, vid=vid)
        return result

    def advance(self, original, previous, t, *args, **kwargs):
        if t >= self.sim.end_time:
            self.active_stage = "tail"
            self.last_time = t
            self.tail += 1
        return original(previous, t, *args, **kwargs)

    def step(self, original, t):
        self.active_stage, self.last_time = "advance", t
        self.previews, self.received, self.choices, self.registered = [], [], [], []
        self.quotes, self.old = {}, set()
        self.levels = {}
        self.batch = dict(time=t, snapshots=0, solves=0, installs=0, commits=[])
        result = original(t)
        self.active_stage = "batch output"
        batch, check = self.ctrl.last_batch, self.ctrl.last_fleet_check
        decisions = self.sim.broker.last_decisions
        am, final = batch.am_assignments, batch.assignments
        inserted = [i.rid for i in batch.insertions]
        if (self.sim.routing_engine._current_tt_factor != self.sim.case["factor"]
                or self.sim.broker.last_snapshot_id != batch.snapshot_id or self.batch["accepted"] != list(batch.admitted)
                or list(decisions) != self.previews or self.registered != list(batch.admitted)):
            self.issue("Unexpected clock, network factor or decision change")
        if set(final) != self.old.union(batch.admitted) or not self.old <= am.keys():
            self.issue("Missing or unexpected installed requests")
        for item in batch.insertions:
            level = self.levels.get(item.rid)
            if (item.search_level != level or item.retried_without_wait != (level == "unlimited_wait")
                    or item.pickup_deadline != self.ctrl.rq_dict[item.rid].t_pu_latest):
                self.issue("Insertion record differs from committed search or deadline", rid=item.rid)
        changes = []
        current = {}
        for rid, vid in final.items():
            current[rid] = _limits(self.ctrl.rq_dict[rid])
            if rid in self.old:
                if current[rid] != self.bounds.get(rid):
                    self.issue("Earlier commitment changed", rid=rid, old=self.bounds.get(rid), new=current[rid])
                if self.previous.get(rid) != vid:
                    changes.append([rid, self.previous.get(rid), vid])
        for rid, quote in self.quotes.items():
            choice = decisions[rid]
            self.offers.writerow([t, rid, *quote, "no_service" if choice is None else choice,
                                  am.get(rid), final.get(rid), int(rid in inserted),
                                  *current.get(rid, (None, None, None))])
        self.batch.update(snapshot=check.snapshot_id, verification=check.status, frozen=check.fleet_digest,
                          solver=check.am_input_digest, old=len(self.old), arrivals=len(self.previews),
                          valid=self.valid_count, choices=len(self.choices), registered=len(self.registered),
                          am_new=[r for r in batch.admitted if r in am], insertions=inserted,
                          retries=sum(i.retried_without_wait for i in batch.insertions),
                          reassigned=changes, assigned=len(final), active=len(self.ctrl.rq_dict))
        repositioning = getattr(self.ctrl, "last_repositioning", None)
        if repositioning is not None:
            self.batch["repositioning"] = repositioning
        _write(self.batches, self.batch)
        self.previous, self.bounds = dict(final), current
        self.step_count += 1
        self.processed += len(self.previews)
        self.batches.flush()
        self.offers_file.flush()
        self.progress(self.step_count, self.processed)
        return result

    def install(self, stack):
        def watch(obj, name, hook):
            old = getattr(obj, name)
            stack.enter_context(patch.object(obj, name, lambda *a, **kw: hook(old, *a, **kw)))

        watch(self.sim, "step", self.step)
        watch(self.sim, "update_sim_state_fleets", self.advance)
        watch(self.ctrl.fleet_state_observer, "observe", self.observe)
        watch(self.ctrl, "preview_insertion", self.preview)
        watch(self.sim.broker.offer_module, "collect_offers", self.publication)
        watch(BasicRequest, "receive_offer", self.receive)
        watch(BasicRequest, "choose_offer", self.choose)
        watch(self.ctrl, "register_accepted_request", self.register)
        watch(self.am, "compute_new_vehicle_assignments", self.solve)
        watch(self.ctrl, "_check_assignments", self.installed)
        watch(self.ctrl, "_commit_insertion", self.commit)

    def finish(self, failed):
        demand = self.sim.demand
        pending = dict(future=sum(map(len, demand.future_requests.values())), active=len(demand.rq_db),
                       waiting=len(demand.waiting_rq), undecided=len(demand.undecided_rq),
                       controller=len(self.ctrl.rq_dict), am=len(self.am.active_requests),
                       vehicles=sum(bool(v.pax or v.assigned_route) for v in self.ctrl.sim_vehicles))
        data = dict(ticks=self.step_count, requests=self.processed, tail_updates=self.tail, pending=pending,
                    stage=self.active_stage, time=self.last_time, issues=self.errors, failed=failed)
        if failed:
            data.update(batch=self.batch, waiting=list(demand.waiting_rq), unassigned=list(self.am.unassigned_requests),
                        assignments=dict(self.ctrl.rid_to_assigned_vid), registered=list(self.ctrl.rq_dict),
                        arrivals=getattr(self, "previews", []), choices=getattr(self, "choices", []))
        with (self.output / "end.json").open("x") as stream:
            _write(stream, data)


def simulate(case, output, progress):
    sim = ManhattanSimulation(case, output)
    with ExitStack() as stack:
        trace = Trace(sim, output, progress, stack)
        trace.install(stack)
        try:
            sim.run()
        except Exception:
            trace.finish(True)
            raise
        trace.finish(False)
