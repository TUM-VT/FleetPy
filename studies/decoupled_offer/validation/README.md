# Stage 2.5.1–2.5.4 functional validation

Use the repository root and the FleetPy environment with a working AM solver. Each output directory must be new. A complete run currently returns **2** because it reproduces outstanding review cases. Read the assertions and the evidence before treating a change in that result as a fix.

```sh
python=/home/dch/miniconda3/envs/fleetpy/bin/python
out=studies/decoupled_offer/results/stage25_new
"$python" -B studies/decoupled_offer/run_validation.py --workers 12 --output "$out/acceptance"
"$python" -B studies/decoupled_offer/run_validation.py --workers 6 --output "$out/replication"
"$python" -B studies/decoupled_offer/compare_validation.py "$out/acceptance" "$out/replication" \
    --workers 6 --output "$out/comparison.json"
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$python" -B -m unittest discover -s test/decoupled_offer -p 'test*.py' -v
```

The [runner](../run_validation.py) sets the worker hash seed to zero and limits native numeric threads to one. Each task uses a fresh process in a `spawn` pool. Each individual AM solve uses a single core. Several fault matrices repeat small simulations within one task. Only the trace files pass to a second multiprocessing pool for analysis. No production source files, global initialization settings or existing output directories need to change.

For a short run append `--cases mixed mixed_reverse dispatch_retry` or select one or more suites with `--suites flow offers freeze dispatch lifecycle`. Choose a fresh output directory for each invocation. Cross-run checks are included when all members of a comparison are available.

| Suite | Coverage |
|---|---|
| [flow](flow.py) | All 24 arrival permutations, mixed passenger and operator refusals with a prior commitment in both input orders, group transfers at capacity and three versions of the five-vehicle example |
| [offers](offers.py) | Native reference search with its own router and copied plans, costs for all feasible candidates, ties, winner, detached results, temporary writes and interrupted publication |
| [freeze](freeze.py) | Fresh simulations with an old rider on board, a new booking and one injected fault before AM. Checks both full validation and the reduced checks when verification is disabled |
| [dispatch](dispatch.py) | Energy, capacity, individual limits, wait retry, detour extension, locks, reassignment, route changes and mid-queue failures |
| [lifecycle](lifecycle.py) | Standard CSV output, midnight, duplicate IDs, optional policy conflicts, malformed offers, failed choices, long and stalled drains |
| [offline checks](audit.py) and [service](service.py) | Dispatch against the saved timeline, terminal user rows, directed stop order, vehicle and passenger events, onboard loads, SOC and native versus continuous time bounds |

## Reading one run

- `manifest.json` captures the revision, study script and fixture hashes, host, command and requested worker count. `simulation_workers.json` lists simulation PIDs. Each `audit.json` contains its analysis PID.
- `summary.json` and `checks.csv` contain the case verdicts and individual checks. Exit 0 means all checks passed, 1 indicates an execution or analysis error, and 2 means at least one completed task needs review. Expected failures before a solve count as successful checks when the trace confirms the correct reason and state. A batch that stops cannot be resumed as a valid result.
- Each simulation task records `trace.json` and `simulation.log`. Consult `error.txt` for unexpected simulation exceptions. The extra `order/audit.json` compares equivalent inputs across runs. `example_control` runs without probes or full consistency checks. `example_unverified` keeps probes with verification disabled. `example` enables both.
- Instrumented flow cases include `requests.csv` and `batches.csv`. The time columns distinguish raw input time and FleetPy's rounded demand time. Wait uses the latter. The outcome column `choice` distinguishes operator rejection (`no_service`), passenger refusal (`-1`) and a booking (`0`). The five digests cover frozen inputs through actual solver entry, omitting only newly admitted IDs from old-state comparisons. The full trace retains the new IDs separately.
- [Repeatability](../compare_validation.py) compares task names, source hashes and assessments after excluding analysis PIDs. It also checks the raw JSON traces, per-request and per-batch tables and check matrix byte for byte. It excludes solver logs and timings. Equal runs can reproduce the same findings.
- [Mutation tests](../../../test/decoupled_offer/test_stage25_validation.py) use the local FleetPy test directory. They verify the audit by tampering with saved evidence in memory, leaving production objects untouched.

All controlled cases use the example network. Passenger refusal, personal hard limits, temporary writes, corrupt routes and a stalled vehicle are deliberate probes. Do not treat their frequency as an estimate for Manhattan.
