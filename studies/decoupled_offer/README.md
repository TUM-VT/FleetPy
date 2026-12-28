# Decoupled offers and batch dispatch

Stage 0 checks the existing FleetPy pooling example for regressions. Stages 1 and 1.1 drive
`BatchAssignmentWithInsertionFleetControl` with pre-admitted requests and real
Alonso–Mora (AM) assignments, routing, vehicle movement and passenger events.
Stage 1.1 uses [FleetStateObserver](../../src/observer/fleet_state/FleetStateObserver.py)
to capture an independent fleet snapshot. The App offer module is outside this
fixture. Do not use the admission counts to estimate an App rejection rate.

Stage 2 runs [DecoupledOfferSimulation](../../src/DecoupledOfferSimulation.py)
through the standard FleetPy entry point. [InsertionOffer](../../src/offer/InsertionOffer.py)
quotes each request independently. [DecoupledOfferBroker](../../src/broker/DecoupledOfferBroker.py)
registers only passengers who accept their initial offer.

## Optional Alonso-Mora repositioning

The default scenarios keep repositioning disabled. To collect a separate 100-request
run with interruptible repositioning, choose a fresh output directory and run

```bash
python -B studies/decoupled_offer/run_collection.py \
    --scenario-config studies/decoupled_offer/scenarios/stage2_repo.csv \
    --collection-id example_repo_900 \
    --output studies/decoupled_offer/results/example_repo_900
```

[stage2_repo.csv](scenarios/stage2_repo.csv) selects `AlonsoMoraRepositioning`,
`op_repo_timestep=900`, `op_repo_horizons=0;2700` and explicit `op_repo_lock=False`.
The interval must be a positive integer multiple of the simulation step. The
base class requires the horizons. This strategy counts rejected origin nodes
since the last trigger, including repeated origins. It runs without a zone
system, sharing rates or a demand forecast. The strategy needs Gurobi.

Pass `--repo-timestep 900` to `run_manhattan_pilot.py`, `run_manhattan.py` or
`python -m studies.decoupled_offer.manhattan.search` when preparing a new run.
Keep separate output roots for each configuration. The native trigger runs at
absolute multiples of the interval, after the current AM solve and recovery.
A window from 0 to 900 seconds excludes the trigger at 900. Use the one-hour
pilot to exercise multiple cycles. The final vehicle drain finishes active
moves without initiating another repositioning cycle.

Only initial `no_vehicle_available` rejections are forwarded. A passenger
declining an offer and an accepted booking recovered by insertion contribute
no rejected origin. Rejections never enter AM. Every preview retains the
actual fleet snapshot. Preview and recovery remove an interruptible target
from a private plan and recompute its baseline cost from the current vehicle
position. An unselected vehicle continues moving. Installing an AM or recovery
plan replaces the move on the selected vehicle.

When enabled, collection writes `audit/repositioning.jsonl.gz` separately
from prediction inputs. Each completed step records its trigger flag, newly
rejected IDs, available vehicle count at a trigger, new moves, interrupted
moves and current targets. Use `2-0_op-stats.csv` for actual distance and
duration of `reposition` legs and completed `repositioning_target` markers.
Include the final drain when reconciling all moves. An empty zone statistics
file is expected without zones.

## Run the Stage 2 example

Run from the repository root in the FleetPy environment with a working Gurobi
license. **FleetPy clears the scenario output directory when starting a run.**
Use a different `scenario_name` in a copy of the scenario file to retain a previous run.

```sh
export PYTHONHASHSEED=0
python -B run_scenarios.py \
  studies/decoupled_offer/scenarios/constant_config_stage2.csv \
  studies/decoupled_offer/scenarios/stage2.csv 1 1 1 warning
```

The [constant configuration](scenarios/constant_config_stage2.csv) selects
`DecoupledOfferSimulation` and `BatchAssignmentWithInsertionFleetControl`.
Only this environment defaults to `broker_type=DecoupledOfferBroker` and
`op_offer_module=InsertionOffer`. Both values are saved in `00_config.json`.
The [scenario](scenarios/stage2.csv) enables fleet verification for five vehicles
and 100 arrivals on the static example network. The original Stage 0 and
Stage 1 drivers retain their admission policies.

Results go to `studies/decoupled_offer/results/stage2_example_100/`. With seed
0 and the reference environment, 95 passengers accept and complete their trips,
including two assigned by insertion. Five requests receive no feasible offer.
Check the initial estimate in `offers`, the decision in `chosen_operator_id`
and the realized times in `pickup_time` and `dropoff_time` in `1_user-stats.csv`.
Each served ID also appears once in each of `rq_boarding` and `rq_alighting`
in `2-0_op-stats.csv`.

The simulation runs 120 decision steps from 0 through 7140 s. After the
7200 s cutoff FleetPy finishes the remaining vehicle tasks without further
offers or optimization. The simulation raises if passengers remain after
the standard final vehicle updates.

## Observe requests before passenger choice

Set `observe_requests` to `True` in a `DecoupledOfferSimulation` scenario to
retain the latest [RequestBatch](../../src/observer/request/RequestState.py)
in `sim.broker.last_request_batch`. The default is `False`, which leaves this
attribute empty. This option produces in-memory observations only.

The [RequestObserver](../../src/observer/request/RequestObserver.py) shares the
controller's detached `fleet_state`. Treat its nested containers as read-only.
Each step publishes one batch after validating all replies and closing preview,
before the first passenger receives an offer. Read it after each successful
`step`, including steps with no arrivals or no feasible offers.

| Field | Contents |
|---|---|
| `new_request_ids` | All delivered inquiries in arrival order, for coverage statistics only. |
| `prediction_requests` | New trips with a feasible initial offer, in arrival order. The limits come from the original pre-preview requests. |
| `reoptimization_requests` | Previously booked trips still waiting and eligible for global vehicle reassignment. Each row gives the current limits and the original `source_snapshot_id`. |

Use `prediction_request_ids` and `reoptimization_request_ids` to address the
two ordered groups. Only the first group receives predictions. A passenger who
declines a feasible quote remains in that group. A later assignment or insertion
cannot change the group's membership. The observer retains a first-prediction
index for the run, so request IDs must be unique within the input.

`fleet_state.travel_time_factor` records the router's additional multiplier
when set. `VehicleState.cl_remaining_time` records a stationary activity's
remaining seconds when available. Derive occupancy from both sides of any
boarding activity already in progress.

With both `observe_requests` and `verify_fleet_state_consistency` enabled,
the broker checks AM eligibility again after registration against the union
of accepted new trips and eligible waiting trips.

Run the observer tests from the repository root with a working Gurobi license.

```sh
PYTHONHASHSEED=0 python -B -m unittest discover -s test/decoupled_offer -p 'test_request_observer*.py' -v
```

## Record a run and generate service labels

Use a fresh output directory for each run. The driver enables request
observation, retains the native files and skips aggregate KPI evaluation.
Ordinary simulations have no recorder attached. From the repository root,
run the 100-request example and the collection tests with a FleetPy environment
and a working Gurobi license.

```sh
export PYTHONHASHSEED=0
python -B studies/decoupled_offer/run_collection.py --collection-id demo --output /tmp/decoupled-demo
python -B -m unittest discover -s test/decoupled_offer -p 'test_collection*.py' -v
```

For another single scenario, pass `--constant-config` and `--scenario-config`.
For a prepared Manhattan run use `--manhattan-case /path/to/case.json` instead.
The case must reference the network and demand on this host. The driver checks
the constant time multiplier and applies it before loading demand. Only the
static, shared router and single-operator BasicRequest workflow are supported.
Each run gets a UUID by default. Assign a unique `--run-id` for each seed and
replay if managing the identifiers yourself.

The callback reads the observation frozen before choice after the step
completes. It reuses the published offers and dispatch result. There is one
input event per step, including empty steps and steps with only initial
rejections. FleetPy executes the remaining trips after the admission window.

| Path | Contents |
|---|---|
| `manifest.json` | Schema version, run identity, code version and local changes, configuration, units, clock, fleet, demand and routing fingerprints. |
| `inputs/events.jsonl.gz` | Pre-choice fleet, ordered first predictions and eligible waiting requests. Each request points to its first prediction via `source_snapshot_id`. |
| `audit/enquiries.jsonl.gz` | All inquiry IDs in arrival order. |
| `audit/dispatch.jsonl.gz` | Bookings, AM assignments, fallback insertions and final assignments per step. |
| `outcomes/offers.csv` | One row per inquiry with initial quote, rejection reason, candidate vehicle, choice and admission. |
| `standard/` | Native FleetPy files used to reconcile passenger and vehicle events. |
| `outcomes/labels.csv` | One row per inquiry with actual service, completion, tail flags and label validity. |
| `summary.json` | Completion marker, counts, pending work, timings, file sizes and SHA-256 checksums. |

Verify each complete run before selecting inputs. Discard failed or incomplete
runs even if some files exist. A recorder failure leaves `failure.json` with
the stage and error. The input reader only needs the manifest and events.
Use the pre-choice events as the sole dynamic input and keep the remaining
tables separate for diagnostics, supervision and evaluation.

```python
from pathlib import Path
from studies.decoupled_offer.collection.recorder import verify_collection
from studies.decoupled_offer.collection.serialization import iter_events

root = Path("/tmp/decoupled-demo")
summary = verify_collection(root)
targets = sum(len(event["prediction_request_ids"]) for event in iter_events(root))
assert targets == summary["counts"]["targets"]
```

Schema 1 uses `(collection_id, run_id, scenario_name, op_id)` plus `snapshot_id`
for an event or `rid_struct` for a trip. Decode CSV `rid_struct` with
`collection.serialization.loads`. The JSON codec uses `$tuple` for tuples
and `$map` for ordered key-value pairs to preserve typed IDs. Native CSV IDs
must remain unique when rendered as text and cannot contain a semicolon.
For Manhattan, multiply base travel times by `travel_time_factor` exactly once.
Observed times are already in simulation seconds.

After the final vehicle updates, `generate_labels` checks passenger decisions,
service vehicle, boarding and alighting positions and times. For `completed`
trips, actual `wait_s` is pickup minus the first prediction time and `ride_s`
is drop-off minus pickup. Zero wait is valid. Times continue beyond midnight.
A `passenger_declined` row retains the first prediction reference. Initial
rejections have status `no_service` and no such reference. Both leave the
durations empty with `wait_valid=0` and `ride_valid=0`. Missing service for
an admitted passenger fails the run.

## Audit a Manhattan pilot

Run paired workers in separate Linux processes from the repository root.
The default data directory must contain the matched Manhattan 2018 demand
and the corrected 2019 network with the static factor file. Override it with
`--data` on both workers if needed. A one-hour window ends at 3600 seconds
exclusive. Use 86400 and fresh paths for the full day. Both workers keep the
same clock, seed, routing multiplier, single-core AM settings and fleet checks.
They drain accepted requests after the last arrival batch.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pilot=studies/decoupled_offer/run_manhattan_pilot.py
root=studies/decoupled_offer/results/pilot
python -B "$pilot" --end 3600 --output "$root/hour_off"
python -B "$pilot" --end 3600 --collect --output "$root/hour_on"
python -B studies/decoupled_offer/validate_manhattan_pilot.py \
    --left "$root/hour_off" --right "$root/hour_on" --workers 30 --output "$root/hour.json"
```

The measured worker uses the F_11 design with 750 vehicles, 50% demand on
11 November, 720 seconds maximum wait and 60% maximum detour. The simulation
runs in order. Only independent simulations and offline event checks can run
concurrently. The validator checks file integrity and the base network before
checking every plan, OD, route leg, ongoing exchange and stop. A single
ordered pass reconciles original demand, initial offers, source references,
effective constraints, assignments, passenger outcomes and actual vehicle
events. The first 01:00 snapshot belongs to the full-day run. Later demand
and the service drain can change actual service across windows.

The comparison uses per-step digests for initial offers including their
candidate vehicle, choices, AM assignments, insertions, installed assignments
and planned visits. It also compares native passenger, vehicle, fleet type and
boundary state files. The process exits with code 2 **after writing the report**
when the two trajectories differ. A failed data check raises an error. Read
`audit.service.native_overruns` separately from `continuous_only_overruns`
because FleetPy rounds deadlines to integer seconds. Use `--compare-only` for
a second comparison of two runs that have already been checked.

The native AM tree search can stop at a wall-time threshold per vehicle.
Compare two repetitions of the same arm before attributing divergence to
collection. For an additional timing-independent tree search diagnostic, use
fresh output paths and make the same change to **both** arms. Keep the
original timed pair for performance reporting.

```python
from pathlib import Path
from studies.decoupled_offer.run_manhattan_pilot import make_case, run

# Run each arm in a separate process. Change collect and the output path together.
case = make_case(Path("data"), 3600)
case["params"]["op_treebuild_timeout_per_veh"] = 0
run(case, Path("studies/decoupled_offer/results/pilot/diag_on").resolve(), collect=True)
```

`metrics.json` reports elapsed and process CPU seconds from simulation
construction through finalization. `net_s` removes the shared comparison
probe from elapsed time. The Linux process peak RSS is in KiB. File sizes
are logical bytes excluding the pilot's case, trace and metrics. The
recorder's in-simulation timing is included in elapsed time. Memory and
time used for offline validation are separate from collection costs.

## Reproduce the checks

Run from the repository root in a FleetPy environment with a working Gurobi
license. The reference used Python 3.10.20, gurobipy 13.0.2 and a single CPU.
Use fresh paths for each report. Both drivers refuse to overwrite existing output.

```sh
export PYTHONHASHSEED=0
python -B studies/decoupled_offer/run_stage0.py --output-dir /tmp/decoupled_pool_reference
python -B studies/decoupled_offer/run_stage1.py --output /tmp/decoupled_three.json
python -B studies/decoupled_offer/run_stage1.py --example --output /tmp/decoupled_pool.json
python -B studies/decoupled_offer/run_stage1.py --example --verify-fleet-state-consistency --output /tmp/decoupled_checked.json
```

The commands above use files included in this repository. Developers with the
separate local test suite can also run
`python -B -m unittest discover -s test/decoupled_offer -v` to check the
Observer, Offer handover, dispatch and reports. The initial-offer tests cover
all 24 orderings of the four requests, compare each of 100 estimates against
native search on deep-copied plans and check the live fleet after each query.
The booking tests track each offer, passenger decision, registration and
pickup through completion, including a passenger who declines a valid quote.

The [Stage 0 reference](stage0_reference.json) was captured on an isolated export
of `c3b8fee` before controller changes. The replay uses the current sources in a fresh
directory and verifies inputs, passenger IDs, service statistics and byte hashes of
six CSV outputs. Different solver versions, platforms or tied optima can change
these results. Inspect `summary.json` before accepting a new reference.

## Stage 1 inputs

- [stage1.csv](scenarios/stage1.csv) overrides the example pooling constants.
  The controller uses one operator and one AM worker, a static network, immediate
  requests and aligned 60 s simulation and optimization steps.
- [requests.csv](scenarios/requests.csv) supplies four simultaneous requests.
  The fixture admits 1–3 and excludes 4. A single-seat vehicle starts at 0.
  Each admitted trip goes from 0 to 3. The return trip exceeds the 300 s
  waiting limit, so only one passenger can be picked up in the original window.
- `--example` uses the 100 trips from `example_100.csv`, five default vehicles,
  Stage 0 initial nodes and full batteries. All 100 IDs are admitted to stress
  dispatch. The original controller and this test have different admission rules.
- These files are inputs to the test driver. Running the new controller via the
  legacy `BatchOfferSimulation.step` would register requests before admission.

## Controller contract

The driver passes a synchronous callback to `time_trigger(t, admit_new_requests)`.
The controller finishes its normal pre-batch work, freezes the live fleet and then
calls the callback with an isolated `FleetState`. The callback registers admitted
requests once via the broker and returns their IDs. These IDs also define the
one-time prediction targets. A later batch can optimize existing orders without
new targets. Stage 1 performs no ML inference.

The scenario boolean `verify_fleet_state_consistency` defaults to `False`.
Use a CSV scenario column, a YAML constant, or either CLI override
(`--verify-fleet-state-consistency` or `--no-verify-fleet-state-consistency`).
Without an override the scenario setting applies. It is independent of logging and
operator policy. Both modes check admission and protect existing assignments and
pickup deadlines. The callback receives detached values and should treat them as
read-only. Their nested lists and dictionaries are mutable.

- Off produces one observation and reports `skipped` with two null digests.
  No comparison copy, private AM snapshot, second fleet read, recursive comparison
  or fleet digest is computed.
- On saves an independent reference, checks the callback copy, then reads the
  live fleet and AM inputs again just before solving. Only admitted requests and
  their necessary index entries may be new. A successful comparison reports
  `passed` with two matching SHA-256 digests. A mismatch stops the run before
  the solve. The CLI writes the failing time, snapshot ID and error, then exits
  with status 1. The underlying routing reference includes a local path, so
  fleet digests are for within-batch comparisons.

The only extra operator setting is `op_constraint_relaxation`. CSV accepts
`waiting:unlimited`, `waiting:900`, `detour:80` or `waiting:900;detour:80`.
A YAML constant can use `{waiting: unlimited}`. Numbers denote the replacement
limit in seconds or percent. For each new booking left unassigned by AM,
search the whole fleet under the original limits first. Only if that fails,
try the configured relaxation, then remove the operator wait limit if doing
so widens the window further. Skip identical limits. The default
`waiting:unlimited` therefore has two levels. Passenger-specific limits
and native stop rounding still apply. The cheapest feasible plan at the
first successful level wins. `InsertionResult.search_level` records
`original`, `configured` or `unlimited_wait`. Only the last level sets
`retried_without_wait`, including a direct retry from the original window.

## Stage 2 initial offers

The simulation loads one offer strategy using the operator's attributes and
routing engine. After updating vehicles and routing, each step passes the
current arrivals from Demand to the broker inside the controller's synchronous
admission callback. Empty steps still optimize existing commitments.

The controller delegates both preview and post-AM insertion to
[decoupled_insertion.py](../../src/fleetctrl/pooling/immediate/decoupled_insertion.py).
It evaluates strictly idle vehicles directly and enumerates other candidates on
private plans. A pickup at the end can reuse its prefix when no earlier pickup
is feasible. Temporary locks, custom stop copies and other unsupported search
conditions select the native fallback for the remaining vehicles.
AM and IRS use [FleetPy's original insertion module](../../src/fleetctrl/pooling/immediate/insertion.py).
The controller retains preview guards, the relaxation policy and plan installation.

Each preview uses the original time windows and the same live fleet. The
search evaluates private working plans and exports only the winning plan as a
detached value. Its utility is cleared because native search may cache the
baseline score. The incremental cost is in `additional_information["delta_cfv"]`.
The preview supports the standard `distance_and_user_times_with_walk` objective
and the offer uses static fares. Both a quote and a service rejection are
`ready`. Only a rejection has a waiting time of `None`. A technical error
raises and marks the batch `failed` without publishing partial results.

## Stage 2 passenger decisions and booking

The broker verifies that the complete set of initial offers matches the
current arrivals and snapshot, then closes preview before delivery.
`sim.broker.offer_module.collect_offers()` returns detached copies until the next batch.
The broker records the corresponding `last_snapshot_id` and `last_decisions`.

| Initial offer | Passenger choice | Recorded choice | Action |
|---|---|---|---|
| No feasible service | Skipped | `None` | Record the rejection reason and remove the request |
| Valid | Decline | `-1` | Keep the quoted offer in the user record and charge no fare |
| Valid | Accept | `0` | Move to waiting and register for service |

An undecided passenger on a valid offer stops the batch before registration.
All decisions precede registration. A booking sets the planning request to
`G_PRQS_ACC_OFFER` and leaves it in AM's unassigned set. Only installation
of a real vehicle plan marks it assigned. Subsequent optimization, insertion
and passenger events cannot request another choice. The service operator
and vehicle are recorded at boarding.

For acceptance counts, use the actual decisions. FleetPy's standard
created-offer count includes a rejection with a nonempty reason.

## Assignment feasibility

AM solves once per batch. Before installing its solution, the controller
checks the stop structure, passenger events and coverage of existing
commitments. A missing commitment stops the run before any vehicle is updated.
For a retained route marked infeasible, the controller also checks the
evaluated stop loads and arrival charge to distinguish these failures from delays.
`am_assignments` records this solution before insertion. Only newly admitted
requests left unassigned by AM enter the insertion queue.

AM and insertion use FleetPy's `PlanStop` time windows. Earliest pickups are
rounded down and latest stop times are rounded up to whole seconds. A change
in travel times can also leave a committed route late even under these
rounded bounds. AM can retain the route when it still matches the vehicle
and passengers. The controller does not reprice the candidate set, rerun
AM or extend a deadline to conceal a delay.

`PlanStop.copy()` follows upstream FleetPy. It preserves execution and
end locks and resets the temporary `infeasible_locked` flag. The insertion
helper caches utility on its input, so the controller gives it a private
copy. Only that search input inherits the live temporary locks. This
preserves the pickup positions allowed by a direct `simple_insert` call
without carrying stale locks into future AM candidates. `VehiclePlan.copy()`
still preserves the plan's feasibility and structural status.

## Inspect a run

Check `summary` for passed, skipped and failed counts. Each completed step
produces two records linked by `snapshot_id`.

- `batches` contains [BatchResult](../../src/observer/batch/BatchResult.py)
  fields (`admitted`, `am_assignments`, `insertions`, `assignments`) and the
  driver's time and plan details. FleetControl publishes the decision as `last_batch`.
- `fleet_checks` contains [FleetStateCheck](../../src/observer/fleet_state/validation.py)
  records with `status`, `fleet_digest` and `am_input_digest`. FleetControl publishes
  the matching record as `last_fleet_check`. A failed check is reported in
  `error` and aborts the solve. No decision is published for that step.

The [OfferResult](../../src/observer/offer/OfferResult.py) and
[offer validators](../../src/observer/offer/validation.py) are independent of
these dispatch records.

The [fleet observer](../../src/observer/fleet_state/FleetStateObserver.py)
reads the public snapshot and, when requested, the private AM inputs.
[Fleet validation](../../src/observer/fleet_state/validation.py) owns the
comparison reference, consistency checks, error and result type. Each public
record registers its exact dataclass with
[`@register_record`](../../src/observer/validation.py). Common validation
therefore has no imports from the individual observation modules. Private
comparison data cannot be passed through the public value-tree validator.

Every insertion records the pickup order and the later of the original
deadline and unrounded planned pickup as the new absolute deadline.
The driver checks every subsequent batch while
the request is active. The request must still be assigned by AM and its
deadline must stay unchanged, even if it moves to another vehicle.
`service` contains actual pickup and drop-off times in seconds.
`late_pickups` and `long_rides` count deviations from the unrounded limits
with a 1e-6 s tolerance for floating-point noise. These are service metrics.
Lost assignments, changed commitments and incomplete service still fail the run.

## Paired performance check

Run on an otherwise idle machine. Use a fresh output directory for each case.

```sh
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B studies/decoupled_offer/benchmark_stage1.py --pairs 6 --output-dir /tmp/three_pairs
python -B studies/decoupled_offer/benchmark_stage1.py --example --pairs 6 --output-dir /tmp/pool_pairs
```

An optional `--reference PATH` compares every run with a prior Stage 1 report
from the same scenario. The comparison covers all batch decisions, insertion
order, effective plans, deadlines and actual service, excluding only the
verification fields. `off.json` and `on.json` contain the warm-up traces.
`benchmark.json` records the dispatch digest, raw samples, medians and ranges.

Each mode warms up once, then runs first in alternating pairs. Elapsed time
covers initialization, simulation and in-memory reporting. It excludes imports,
JSON output and the cross-run comparison. Observer time sums public observation,
reference preparation and pre-solve verification without double-counting the
second extraction. Memory runs use a fresh process for each mode on macOS or
Linux. Each reports process peak RSS on an untraced run and the largest Python
allocation peak within a single call to each phase on a separate rerun.
These peaks are measured independently and cannot be added.

## Stage 2 matched replay and performance

[run_stage2_pairs.py](run_stage2_pairs.py) runs each stage in a fresh process.
The first Stage 2 run uses the production simulation step and verifies every
pre-AM snapshot. Its ordered bookings become the Stage 1 admission input for
every replay, including empty batches. Both stages load the full demand.
Stage 1 follows its original post-dispatch confirmation path. Both stop
optimizing at the same cutoff and finish existing trips through vehicle events.

Run from the repository root with a working Gurobi license. Supply a fresh
output path. The four-trip fixture uses one seat and dispatches at 0 and 60 s.
The 100-trip example uses the standard initial location and SOC draws.

```sh
python -B studies/decoupled_offer/run_stage2_pairs.py \
  --cases four,example --pairs 4 --output /tmp/stage2_small
python -B studies/decoupled_offer/summarize_stage2.py \
  /tmp/stage2_small --output /tmp/stage2_small.csv
```

Optional Manhattan cases use local FleetPy data. For example, `mh800w300s50`
uses 800 four-seat vehicles, a 300 s initial wait limit and the 50% sample.
The default sample is 20%. The experiment starts at 08:00, samples distinct
initial nodes with seed 0, and applies a single fixed multiplier to the
preprocessed router before the first step. It requires the network and matrices
in `data/networks/Manhattan_2019_corrected/base`, the network's single-row
`2018-11-12_mean_tt_factor.csv`, and the corresponding
`2018-11-12_sample_20_1.csv` or `2018-11-12_sample_50_1.csv` in
`data/demand/Manhattan_2018/matched/Manhattan_2019_corrected`.

On Linux, choose distinct physical cores available to the process. Each CPU
runs one case at a time and keeps both stages of a pair on that CPU. Omit
`--cpus` for serial execution without affinity. Native AM stays single-core.

```sh
python -B studies/decoupled_offer/run_stage2_pairs.py \
  --cases mh800w300,mh600w300,mh800w120,mh800w60 --cpus 16,18,20,22 \
  --minutes 60 --pairs 2 --output /tmp/stage2_hour
python -B studies/decoupled_offer/summarize_stage2.py \
  /tmp/stage2_small /tmp/stage2_hour --output /tmp/stage2_summary.csv
```

Each case contains verification and profiling reports, alternating timing
pairs, logs and a `timings.csv`. The [worker](benchmark_stage2.py) checks
initial vehicles, OD and arrival order, AM assignments, insertion sequence,
stop order, actual passenger events, vehicle leg hashes and final state.
The [summary](summarize_stage2.py) checks every saved run against the first
Stage 2 run and reports numeric differences in planned times and constraints
with a 1e-8 s absolute limit. It counts cross-stage snapshot differences
separately. A mismatch within a verified admission always aborts that run.

- Timed pairs disable verification and phase instrumentation. `simulation_s`
  includes steps and the final drain. `total_s` adds initialization. Both
  exclude imports, inter-step auditing, report I/O and standard evaluation.
  Percent changes use the median of individual paired ratios. The median
  difference in peak RSS includes all process memory up to the end of service.
- [Stage2Metrics](stage2_metrics.py) separately measures offer preparation
  through validation, snapshot extraction, native AM and insertion. The offer
  phase includes preview, search and plan copying. These nested times overlap.
  `preview_work_copy_calls` counts copies of installed plans. Candidate copies
  and additional private copies are recorded separately. Profiling times
  include timer overhead and stay out of the paired speed comparison.

## Stage 2.5 functional validation

The [validation guide](validation/README.md) covers the isolated scenario and
analysis pools, evidence formats, expected fault cases and repeatability checks.
The [runner](run_validation.py) exercises independent quotes, frozen fleet
state, passenger choice, booking, AM, insertion and final service. Results
stay under a separate output directory for each run.

## Stage 2.5.5 Manhattan

The [full-day study](manhattan/README.md) adapts eight Manhattan demand days to
three service designs and fourteen one-factor comparisons. Start it manually
on Ubuntu with `bash studies/decoupled_offer/launch_manhattan.sh`. The launcher
uses tmux for the input checks, short validation, simulations and offline audits.
Each run uses a fresh directory under `results/stage255/`.

## Manhattan multiscale search

The registered grid in `scenarios/manhattan_multiscale.csv` crosses the 10%, 20% and
50% demand samples with nine proportional fleet sizes, three waiting limits and three
detour limits on November 12, 15 and 17, 2018. Keep all variants of each day in one
data split. Use the existing FleetPy environment and the same static network, vehicle,
AM and offer settings as the Manhattan collection pilot. Each worker uses one CPU.

Run from the repository root on Ubuntu with the four batch tool scripts in `TOOL`.
Choose a fresh absolute `BASE` on the local SSD for each independent experiment.
Keep inputs, code and environment fixed until completion. The scheduler checks the
tool version and installs its hooks only in the newly prepared runner.

```bash
S="$PWD/studies/decoupled_offer/manhattan"
RUN="$BASE/run"
python -B -m studies.decoupled_offer.manhattan.search --output "$BASE/cases"
python -B "$TOOL/batch.py" prepare "$RUN" --host ubuntu --repo "$PWD" \
    --adapter "$S/search_adapter.py" --jobs "$BASE/cases/jobs.jsonl" --workers 30
python -B "$S/search_schedule.py" "$RUN"
python -B "$RUN/batch.py" start "$RUN"
python -B "$RUN/batch.py" status "$RUN"
```

For a separate smoke run, prepare a different directory and pass `--limit 3 --end 300`
to the generator. Each job has a fresh run ID. Its worker verifies input hashes,
measures the unchanged simulation and checks the collection and service labels.
See `results/<scenario_name>/run/` and `results/<scenario_name>/metrics.json` in the
batch. Use `search_adapter.verify_result(job, output)` for a repeat integrity check.
Use `validate_manhattan_pilot.audit(output / "run", workers)` with the original input
files for the independent, more expensive per-event and trajectory checks.

The controller schedules the smaller tiers first and uses observed durations to
avoid starting jobs too late. From 23:00 to 07:30 Europe/Berlin it admits no jobs.
Interrupted attempts restart from the beginning. It retains at most two existing
attempts overnight, longest elapsed time first. A job qualifies after 12 hours or
after 6 hours at 50% demand if elapsed time divided by progress exceeds 15.5 hours.
The retained set cannot grow during the night. Manual `pause "$RUN" --now --hold`
takes precedence and needs an explicit `resume "$RUN"`. The controller runs inside
tmux and must stay alive. A host reboot needs manual inspection. The displayed ETA
is workload time and excludes future quiet periods. See `quiet-hours.jsonl` for actual
transitions. The overnight rules use the local calendar including DST.

After all 729 jobs pass, run the following command once with a new output directory.

```bash
python -B -m studies.decoupled_offer.manhattan.search_summary --run "$RUN" --output "$BASE/summary"
```

The two daily yields count absolute waiting errors of at least 60 seconds and ride
errors of at least 120 seconds per 1,000 enquiries. References are 150, 300 and
750 vehicles at 12 minutes and 60% detour. The screening compares balanced yields
and day-level coverage, using unfiltered vehicle-request pairs as a cost proxy.
The shortlist still needs graph measurements and held-out prediction experiments.
