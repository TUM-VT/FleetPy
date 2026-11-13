# Development Log: Source Changes

This is the current source-scoped development record. It contains only
modifications within `src/` outside the preprocessing tree, including the
runtime source documentation. It does not contain experiment configurations,
input-data processing, analysis scripts, result exports, or local account work.

Before changing an in-scope source file, read this record and the relevant
source. Read `DEVELOPMENT_LOG.md` as well when the task also affects other
project areas. After such a source change, update the matching implementation
entry here and its current-source copy in the complete development log.

Descriptions below represent current code. Function names are stable
references; historical line numbers and old snapshots are not authoritative.

## `src/misc/config.py`

### Shared network-mode normalization

- `normalize_network_mode` resolves absent, null, blank and case-insensitive
  `None`/`none` values to `none`. Explicit `static` and `dynamic_mfd` remain
  supported; unknown values fail validation.
- Simulation startup, routing, zoning, pricing and Alonso-Mora workers use
  this shared parser. The default is native network-file behavior.

## `src/FleetSimulationBase.py`

### Network mode and initialization

- The scenario input `network_mode` accepts `none`, `static` or `dynamic_mfd`
  and defaults to `none`. Initialization validates the mode and stores it
  explicitly in the result configuration.
- Static mode rejects an explicitly configured `nw_dynamic_f` and a scheduled
  `mfd_speed` road-pricing tariff.
- Native mode rejects MFD-dependent pricing while retaining ordinary fixed
  and time-of-day pricing. Existing explicit scenario modes keep their values.
- After attaching the zone system, initialization calls
  `initialize_static_travel_times` before initializing routing consumers.
  MFD-zone edges receive fixed free-flow travel times; other edges retain
  their loaded base travel times.

### Representative request weight

- Initialization validates `wrq` as a positive finite value with default
  `1.0` and stores the explicit value in the result configuration.
- Selected PV routes and optional background-PV demand are registered through
  `assign_route_to_network` with `self.request_weight`.
- Moving MoD positions are synchronized with the routing engine using the same
  equivalent-vehicle weight. Vehicle objects, assignments, capacity, movement,
  and status updates remain physical and unreplicated.

### Background-demand injection and traffic output

- `_assign_new_background_routes` obtains due background trips from
  `Demand.get_new_background_trips`, computes each OD route, and calls
  `assign_route_to_network(route, trip_time, arrival_time, self.request_weight)`.
  These trips enter the PV priority queues without creating traveler records.
- Initialization, injection, and skipped-route messages use the term
  `background` in the runtime log.
- `record_stats` asks routing engines that provide
  `write_zone_speed_timeseries` to write `zone_speed_timeseries.csv` into the
  active result directory.

## `src/ImmediateDecisionsSimulation.py`, `src/BatchOfferSimulation.py`, `src/BrokerSimulation.py`, and `src/RLBatchOfferSimulation.py`

### Network, traffic, and request-processing sequence

- The simulation environments invoke background-demand injection after the
  network update and before broker processing of new requests.
- The Immediate and Batch environments integrate the network/pricing update
  and fleet-controller notification into their request-processing sequence.
  Moving MoD positions are synchronized before the congestion update; fleet
  controllers receive changed travel times before processing new requests.

## `src/routing/NetworkBasic.py`

### Native, static and dynamic network modes

- `set_network_mode` validates `none`, `static` or `dynamic_mfd`. Routing
  defaults to `none`, which reads the selected network's base and native
  time-dependent travel-time inputs without applying MFD equations.
- `_update_file_network_state` advances PV queues and traffic counts before
  loading due TT files or factors. It then refreshes zone queue speeds from
  `sum(distance) / sum(effective_edge_tt)`, including the current factor,
  without changing individual edge times. Python/C++ routing updates and
  route-cache invalidation retain their native file-loading behavior.
- Static mode rejects
  an explicit dynamics file, clears automatically discovered time-dependent
  TT sources, and removes any active scalar travel-time factor.
- `initialize_static_travel_times` evaluates each configured MFD at zero
  accumulation and sets its zone's directed edges to
  `distance / (v_kmh / 3.6)` once. Zones without an MFD and unmapped edges
  retain their loaded base travel times.
- Static initialization uses the same fixed free-flow speed for the zone's PV
  queue, invalidates routing caches when needed, and invokes the backend
  edge-update hook. It is completed before the first routing query.
- Static `update_network` continues PV queue advancement, moving-MoD and
  exogenous accounting, and traffic snapshots without changing edge travel
  times in response to accumulation.
- Dynamic `update_network` applies a scheduled TT source when present and then
  updates mapped edges from the current MFD speeds.

### Dynamic travel-time inputs, updates, and reset behavior

- `_load_tt_folder_path` supports time-indexed travel-time folders and
  time-indexed scalar travel-time factors from a dynamics file.
- `load_tt_file` applies either edge travel times or the selected scalar
  factor. `reset_network` selects a recorded time-dependent network state for
  forecasting use.
- `_set_edge_tt` updates the edge object and both node lookup caches. It
  avoids writes when the new value is numerically unchanged.
- `get_section_infos` and the routing cost methods use the active travel-time
  factor when configured. An MFD edge update clears that factor before
  installing zone-derived travel times.

### Zone mapping and MFD edge travel times

- `_get_zone_to_edge_cache` groups directed edges by zone using each edge's
  origin position `(origin_node, destination_node, 0.0)`.
- The cache supplies summed directed zone lengths in kilometres through
  `set_mfd_network_lengths` before traffic counts are first refreshed.
- `_get_zone_average_speed_from_mfd` first checks a function registered with
  `set_zone_mfd_function`, then the attached zone system's
  `get_mfd_average_speed` interface.
- `_update_dynamic_edge_travel_times` converts available MFD speeds to edge
  travel times and resets routing caches only when needed. Zones without a
  valid MFD speed retain their loaded edge travel times.
- `_get_mfd_section_infos` exposes the corresponding section calculation.
  `_get_zone_queue_speed` separately selects the speed for the PV queue.
- `_compute_fixed_zone_queue_speeds` derives
  `sum(edge_distance) / sum(edge_tt)` from the initially loaded directed edges
  for zones without an MFD. This fallback advances PV through those zones
  without overwriting individual edge travel times. Static MFD queues instead
  use their initialized free-flow speeds.

### PV priority-queue bathtub model

- `_get_zone_priority_queue_state` stores cumulative weighted entries `E`,
  completions `G`, shared distance progress `z`, speed `v`, update time,
  sampled entry/completion counters, and a min-heap of completion thresholds.
- `_build_route_zone_segments` converts a route into contiguous
  `(zone_id, distance)` segments.
- `_schedule_pv_route_trip`, `_admit_scheduled_pv_route_trips`, and
  `_continue_pv_route_trip` manage route starts and zone-to-zone continuation.
- `_register_zone_trip` inserts each segment into its zone queue;
  `_advance_zone_priority_queue_state` advances shared progress and transfers
  completed segments onward.
- Each route remains one logical descriptor carrying a positive
  equivalent-vehicle weight. Weighted `E/G` counters record equivalent
  vehicles; sampled `E/G` counters retain logical PV trip counts.
- `assign_route_to_network(route, start_time, end_time, number_vehicles)`
  registers a weighted route in these queues. `end_time` is accepted for
  interface compatibility but is not used by the queue model.

### Combined traffic counts and update order

- `update_mod_zone_vehicle_counts` rebuilds moving-MoD counts from current
  vehicle positions. It retains separate physical and weighted counts and
  does not insert MoD vehicles into the PV priority queues.
- `_set_pv_zone_vehicle_count_from_priority_queue`,
  `_get_zone_priority_queue_active_count`, and
  `_get_zone_priority_queue_sampled_active_count` derive weighted and sampled
  PV counts from the queue counters.
- `_update_current_zone_vehicle_counts` admits due PV trips, advances queues,
  refreshes combined totals, and refreshes queue speeds before edge-TT updates.
- `_refresh_total_zone_vehicle_counts` combines weighted PV, weighted moving
  MoD, and interpolated exogenous counts:
  `N_z = N_PV,weighted,z + N_MoD,weighted,z + k_exogenous,z(t) * L_z`.
- `get_current_zone_vehicle_counts` exposes a copy of this combined state.
  `get_current_zone_mfd_speeds` exposes recorded dynamic MFD speeds for
  consumers such as road pricing without recalculating congestion.

### Zone-speed result time series

- `_record_zone_speed_snapshot` records the traffic state of every mapped
  zone after a native-file, dynamic-MFD or static traffic-state update. A repeated
  update at the same simulation time replaces the earlier snapshot.
- `write_zone_speed_timeseries` exports `simulation_time`, `zone_id`,
  `vehicle_count`, `sampled_pv_vehicle_count`, `pv_vehicle_count`,
  `physical_mod_vehicle_count`, `mod_vehicle_count`,
  `exogenous_vehicle_count`, `avg_speed_mps`, `avg_speed_kmh`, and
  `speed_source`.
- `vehicle_count` is the final equivalent accumulation used by the MFD.
  Dynamic speed sources distinguish `mfd`, `fixed_base_tt`, and
  `unavailable`. A non-MFD zone can therefore report its fixed queue speed;
  a zone without an available speed has blank speed values.
- Static snapshots distinguish `static_mfd_free_flow` from
  `static_base_tt` for fallback zones.
- Native snapshots distinguish `network_base_tt` from `network_file_tt`.
  All three modes use the same weighted PV, weighted moving MoD and optional
  exogenous components, output columns and sampling behavior. Exogenous
  counts do not affect native TT or queue speeds. No native snapshot is
  exposed as an MFD speed.

### Supporting routing and position changes

- `return_position_coordinates` interpolates metric coordinates between edge
  endpoints; longitude/latitude helper methods support geographic output.
- `return_route_infos` accumulates route arrival time and distance from the
  current edge position.
- `move_along_route` advances vehicles over successive edges using the current
  section travel time and distance, with diagnostics for blocked edges.

### Equations and calculation rules

| Rule | Source reference | Formula / implementation | Purpose |
| --- | --- | --- | --- |
| Travel-time factor | `get_section_infos` | `tt_effective = tt_stored * current_tt_factor` | Applies a scalar factor without changing edge distances. |
| Static MFD edge TT | `initialize_static_travel_times` | `tt_e = distance_e / (v_free,z / 3.6)` | Fixes MFD-zone edges at free flow. |
| Dynamic edge TT | `_update_dynamic_edge_travel_times`; `_get_mfd_section_infos` | `tt_e = distance_e / speed_z` | Uses the current MFD speed. |
| Non-MFD PV queue speed | `_compute_fixed_zone_queue_speeds` | `speed_z,base = sum(d_e) / sum(tt_e)` | Advances PV while preserving individual edge TTs. |
| Native PV queue speed | `_compute_fixed_zone_queue_speeds` | `speed_z,file = sum(d_e) / sum(tt_effective,e)` | Refreshes queue speeds after native file/factor updates. |
| TT equality tolerance | `_set_edge_tt` | `abs(tt_old - tt_new) <= 1e-9 * max(1, abs(tt_old), abs(tt_new))` | Avoids redundant writes and cache resets. |
| PV queue progress | `_advance_zone_priority_queue_state` | `z_t = z_last + (t - t_last) * v` | Advances the zone's shared distance progress. |
| Active PV count | `_get_zone_priority_queue_active_count` | `N_PV,z = max(E_z - G_z, 0)` | Counts weighted active PV segments. |
| Queue-entry projection | `_register_zone_trip` | `dt_projected = max(t_start - t_last, 0)`; `z_projected = z + dt_projected * v` | Projects progress to a segment's entry time. |
| PV completion threshold | `_register_zone_trip` | `theta = distance_remaining + z_projected`; complete when `theta <= z` | Determines queue completion from the min-heap. |
| Total zone vehicles | `_refresh_total_zone_vehicle_counts` | `N_z = N_PV,weighted,z + N_MoD,weighted,z + k_exogenous,z(t) * L_z` | Combines all road-traffic contributions. |
| Vehicle-count conversion | `_get_zone_to_edge_cache`; `NetworkZoneSystem.get_mfd_average_speed` | `k_z = N_z / L_z` | Converts accumulation to density in veh/km. |
| Edge-position interpolation | `return_position_coordinates` | `coord = rel_pos * coord_destination + (1 - rel_pos) * coord_origin` | Converts an edge position to metric coordinates. |
| Partial-edge movement | `move_along_route` | `t_next = t_last + (1 - rel_pos) * tt_edge`; `rel_end = (t_end - t_last) / tt_edge + rel_pos` | Advances along a partially traversed edge. |

The routing layer accepts externally supplied MFD functions rather than
defining the concrete parabolic equation. Returned speeds must use network
distance units per second so that `distance / speed` produces seconds.

## `src/routing/NetworkBase.py` and `src/routing/NetworkTTMatrix.py`

### Weighted route-assignment interface

- The `number_vehicles` argument represents a positive equivalent-vehicle
  weight for one logical route.
- Routing backends without traffic-state modeling retain the interface and
  ignore the weight.

## `src/routing/NetworkBasicCpp.py` and `src/fleetctrl/pooling/batch/AlonsoMora/AlonsoMoraParallelization.py`

### Backend and worker initialization

- The C++ routing backend receives changed edge travel times through the
  routing update hook, including the one-time static free-flow initialization.
- Alonso-Mora workers receive the selected `network_mode`, attach the zone
  system in static mode, and initialize static travel times before routing
  consumers use the network. Omitted modes select native file behavior in
  both main and worker routing; static initialization remains consistent.

## `src/infra/NetworkZoning.py`

### Data-driven MFD configuration

- In `none` mode, `NetworkZoneSystem` skips the MFD parameter loader even
  when that field is inherited from shared settings. MFD parameters remain
  empty and their file path unset; configured exogenous profiles are loaded
  independently for traffic accounting.
- `NetworkZoneSystem` requires a valid `mfd_parameters_file` in both
  `static` and `dynamic_mfd` modes. The default is `mfd_parameters.csv`;
  relative paths resolve against the general zone directory and absolute
  paths are accepted.
- The required fields are `zone_id`, `mfd_type`, `v_kmh`, and `gamma`.
  The loader rejects missing or empty files, missing fields, non-finite
  values, non-integer or unknown zone IDs, duplicate zones, non-positive
  coefficients, and unsupported MFD types.
- Only `mfd_type=parabolic` is supported:
  `q(k) = v_kmh * k - gamma * k^2`.
- Routing supplies directed road lengths `L_z` in kilometres. Dynamic speed is
  `max((v_kmh - gamma * (N_z / L_z)) / 3.6, 0.1)` in m/s.
  Static speed is `v_kmh / 3.6`, independent of accumulation and road length.
- `get_mfd_critical_accumulation` derives
  `N_critical,z = [v_kmh / (2 * gamma)] * L_z`.
  Zones without an MFD or assigned network length have no critical
  accumulation. Zones without an MFD retain their existing edge travel times.

### Time-varying fixed exogenous density

- The optional `mfd_exogenous_density_file` resolves relative to the
  network-specific zone directory; absolute paths are accepted. All three
  network modes load it when configured, using the same interpolation and
  directed-length conversion, independently of how travel times are obtained.
- Required columns are `simulation_time`, `zone_id`, `normalized_profile`,
  `reference_density_veh_per_km`, `zone_scale`, and
  `exogenous_density_veh_per_km`.
- Validation requires finite values, unique zone/time rows, non-negative times
  and densities, positive scale factors, a normalized profile in `[0, 1]`,
  and coverage of the complete simulation horizon for each supplied zone.
- Dynamic mode requires exactly the configured MFD zones and excludes zones
  without an MFD. Static and native modes validate supplied zones against the
  zone system; native mode does not require an MFD parameter file.
- The loader checks
  `exogenous_density_veh_per_km = reference_density_veh_per_km * zone_scale`.
- `get_mfd_exogenous_density` linearly interpolates the fixed curve;
  `get_mfd_exogenous_vehicle_count` multiplies it by directed zone length.
  Omitting the file leaves exogenous density at zero.

### Route-toll interfaces

- `get_route_toll_cost` retains the generic route-based toll interface.
- `get_pv_route_toll_cost` delegates to a PV-specific policy quotation when
  available and otherwise uses the generic route toll. Scheduled PV tariffs
  therefore enter PV mode choice separately from generic MoD toll handling.

## `src/infra/RoadPricing.py`

### Static and myopic zone-distance pricing

- `validate_network_pricing_mode` rejects myopic MFD pricing in `none` mode
  and scheduled MFD-speed tariffs outside `dynamic_mfd`. Startup, the policy
  loader and MFD-dependent policy constructors apply the same checks.
- `StaticZoneDistancePricing` applies configured fixed distance coefficients
  by zone.
- `MyopicMFDZoneDistancePricing` reads the active zone system's
  `mfd_parameters` rather than separate `rp_k_critical_dict` or
  `rp_k_critical_file` inputs.
- For the parabolic MFD, `k_critical = v_free / (2 * gamma)` and
  `k_current = N_z / L_z`. The coefficient is
  `min(max_coeff, base_coeff * k_current / k_critical)`.
- Missing MFD parameters, counts, or zone lengths follow `rp_mfd_fallback`.
  The update interval is controlled by `rp_update_interval`.
- Pricing uses the routing engine's combined traffic snapshot.
  `5_road_pricing_info.csv` records the coefficient, `vehicle_count`,
  `density_veh_per_km`, and `critical_density_veh_per_km` for auditing.

### Scheduled PV cordon and distance tariffs

- `ScheduledZoneTariffPricing` implements `scheduled_zone_tariff`.
  Inputs select `rp_charge_type` (`cordon` or `distance`),
  `rp_tariff_basis` (`time_of_day` or `mfd_speed`), and
  `rp_tariff_schedule_file`.
- Required schedule columns are `charge_type`, `tariff_basis`, `zone_id`,
  `time_start`, `time_end`, `speed_min_kmh`, `speed_max_kmh`,
  `speed_band`, `entry_fee_cent`, and `distance_rate_cent_per_m`.
- Time-based tariffs must cover the simulation horizon. MFD-speed tariffs
  require contiguous speed bands from zero to an unbounded final range for
  every MFD zone.
- Cordon charges apply at each transition into a new zone, excluding the
  route's initial zone. Distance charges sum consecutive origin-zone route
  segments using their distances and applicable rates.
- Route quotations use projected segment-entry times and round only the
  complete route total to cents.
- `mfd_speed` selects bands from
  `NetworkBasic.get_current_zone_mfd_speeds()`, using the network's recorded
  state without recalculating a speed for each PV route.
- `rp_tariff_update_interval` defaults to 300 seconds and controls the
  MFD-speed tariff refresh independently of the network update frequency.
  `set_update_interval(seconds)` supports programmatic adjustment.
- Scheduled pricing uses the PV-specific toll interface. Its generic MoD toll
  coefficients are cleared, leaving MoD fare and operating-toll calculations
  separate from the scheduled PV policy.
- `road_pricing_method` values `None`, `none`, `off`, and `disabled`
  disable road pricing.

## `src/demand/TravelerModels.py`

### Request context, weights, and toll reporting

- `RequestBase.__init__` retains the routing engine, initializes the request
  toll to zero, and validates the positive finite scenario `wrq` with default
  `1.0` without duplicating traveler objects.
- `RequestBase.record_data` writes `included_toll` and `rq_weight` with the
  other user statistics.
- `UserUtilityRequest.choose_offer` and `PTUtilityRequest.choose_offer`
  retain the selected offer's toll alongside its fare.

### Multinomial mode-choice inputs and direct-route attributes

- `INPUT_PARAMETERS_MultinomialLogitRequest` replaces the former
  `value_of_time` input with mandatory `beta_time` and `beta_money`.
  `private_vehicle_full_costs_per_m` remains a monetary cost per distance.
- `MultinomialLogitRequest.__init__` retains the demand row and treats
  missing or `NaN` values as absent. Valid request-specific coefficients
  override scenario values.
- `_apply_precomputed_direct_route_infos` accepts the standard direct-route
  fields and aliases `pv_travel_time` / `pv_tt` and
  `pv_travel_distance` / `pv_distance`.
- `_compute_pv_toll` retrieves the current best PV route and prefers
  `get_pv_route_toll_cost`, falling back to `get_route_toll_cost`.
  If zoning, a callable toll interface, or a route is unavailable, the toll
  is zero.
- Optional `private_vehicle_parking_fare` adds a fixed per-PV-trip monetary
  cost and is recorded as `included_park_costs` when PV is selected.
- One global `mode_choice_asc_<mode>` is supported for each of `pv`, `walk`,
  `bike`, `pt`, and `mod`. Missing ASCs default to zero; every ASC may be
  overridden per request. There is no distance-band ASC configuration or
  automatic reference-mode normalization.

### Choice set, utility calculation, and numerical stability

- `_compute_external_mode_utilities` always includes PV and walking and
  includes cycling when a bike speed is supplied. Walking and cycling speeds
  must be positive.
- `_compute_pt_utility` includes PT when the row supplies `pt_utility` or
  `tt_pt`. A direct `pt_utility` overrides the calculated utility.
  `tt_pt` is converted from minutes to seconds; PT fare uses `beta_money`
  and transfers use the separate `pt_transfer_penalty`.
- `_compute_mod_offer_utilities` includes every non-declined MoD offer and
  converts waiting time, driving time, and fare to floats. Missing or `NaN`
  fare is treated as zero.
- `_compute_mode_choice_probabilities` scales utilities with `log_alpha`
  and subtracts their maximum before exponentiation to avoid overflow.
- `choose_offer` samples from the combined choice set, records the highest
  available MoD utility, and retains the selected offer's fare and toll.
  Selected PV records the current route toll; walking, cycling, and PT record
  zero request fare and toll.

### Mode-choice output

- `_get_selected_mode_travel_time` records `selected_mode_travel_time` in
  seconds: PV uses direct-route TT, walking/cycling use direct distance divided
  by speed, PT uses `tt_pt * 60`, and MoD uses offered waiting plus driving time.
  A PT utility override without `tt_pt` has no recorded duration.
- `_add_record` exports utilities and probabilities for every considered
  alternative as semicolon-separated `mode:value` pairs, along with
  `highest_mod_utility`.

### Equations and units

| Rule | Source reference | Formula / implementation |
| --- | --- | --- |
| Global ASC | `_get_mode_choice_asc` | `ASC_m = mode_choice_asc_m`, or `0` when omitted |
| Walking | `_compute_external_mode_utilities` | `t_walk = d_direct / v_walk`; `U_walk = ASC_walk - beta_time * t_walk` |
| Cycling | `_compute_external_mode_utilities` | `t_bike = d_direct / v_bike`; `U_bike = ASC_bike - beta_time * t_bike` |
| PV | `_compute_external_mode_utilities` | `U_PV = ASC_PV - beta_time * t_direct - beta_money * (cost_per_m * d_direct + toll + parking_fare)` |
| PT | `_compute_pt_utility` | `U_PT = ASC_PT - beta_time * (tt_pt_min * 60) - beta_money * fare_PT - transfer_penalty * transfer` |
| MoD | `_compute_mod_offer_utilities` | `U_MOD,o = ASC_MOD - beta_time * (t_wait + t_drive) - beta_money * fare_o` |
| MNL probability | `_compute_mode_choice_probabilities` | `P_i = exp(log_alpha * U_i) / sum_j(exp(log_alpha * U_j))`, evaluated in max-shifted form |

`beta_time` is expressed per second. Routing, walking, cycling, and MoD times
are in seconds; PT minutes are converted explicitly. Monetary inputs,
including MoD/PT fares, PV distance cost, parking, and tolls, share the currency
unit used by `beta_money`. `log_alpha` is a separate Logit scale factor.

### Additional request models

- `BasicRequestDeclineToPV` extends `BasicRequest` with a private-vehicle
  fallback when the normal MoD decision rejects the offered service.
- `PTUtilityRequest` evaluates its PT alternative from `tt_pt` in minutes,
  `mode_choice_asc_pt`, and `alpha_t_P`, and compares it with non-declined
  MoD offers using waiting, driving time, and fare. The chosen MoD offer's
  toll remains separately recorded. This earlier maximum-utility model is
  distinct from the MNL utilities and scale described above.

## `src/demand/demand.py`

### Optional background-PV demand

- `rq_pv_as_background` defaults to `False`. Valid demand rows, including
  rows marked `rq_pv == 1`, therefore enter the configured traveler model by
  default.
- When the switch is enabled, `Demand.load_demand_file` classifies rows whose
  numeric `rq_pv` equals one as background traffic. These rows do not create
  travelers or enter mode choice. Missing/blank markers, other values, and
  files without the column retain ordinary request behavior.
- Background rows are grouped in `future_background_trips` using their
  simulation-step-rounded `rq_time`. `get_new_background_trips` releases
  them with the same time-step semantics as ordinary requests.
- Classification does not itself scale demand. Network injection applies the
  representative route weight in `FleetSimulationBase`.

## `src/fleetctrl/PoolingIRSOnly.py`

### Dynamic network travel-time updates

- `PoolingInsertionHeuristicOnly.inform_network_travel_time_update` runs
  after the network has applied changed travel times and before new requests
  are processed.
- It first refreshes active vehicle routes through
  `SimulationVehicle.update_route`, then recalculates non-empty committed
  `VehiclePlan` objects using
  `update_tt_and_check_plan(..., keep_feasible=True)` and updates objective
  values.
- Confirmed requests are not reassigned or cancelled by this refresh. For
  infeasible plans, `keep_feasible=True` retains the stop sequence and locks
  the affected prefix according to `VehiclePlan` semantics.
- An INFO message reports rerouted vehicles, refreshed plans, and retained
  infeasible plans for each network update.

### MFD-based destination hard gating

- `op_mod_destination_gating` is operator-specific and disabled by default.
  Enabling it requires `network_mode: dynamic_mfd`, a finite positive
  `op_mod_destination_gating_close_ratio`, and
  `0 <= op_mod_destination_gating_open_ratio < close_ratio`.
- The default gate closes at `N_z / N_critical,z >= 1.0`, remains closed
  through the hysteresis band, and reopens only below `0.9`.
  Critical accumulation comes from
  `NetworkZoneSystem.get_mfd_critical_accumulation`; live accumulation comes
  from the routing engine's weighted PV + weighted MoD + exogenous snapshot.
- The check follows the identical-origin/destination check and precedes
  reservation or insertion processing. Rejection uses the existing rejection
  path without temporary assignment, excluding MoD from that request's MNL
  alternatives.
- Existing trips, empty movement, and repositioning remain unaffected.
  Unmapped destinations and zones without an MFD remain open.
- Enabled decisions are buffered by time step and exported to
  `5-<operator_id>_mod_destination_gating.csv` with destination zone, live and
  critical accumulation, load ratio, before/after state, `allow`/`reject`,
  and transition reason. Disabled operators do not create this output.

## `src/evaluation/standard.py`

### Request-weighted standard evaluation

- Standard evaluation reads `rq_weight` with a backward-compatible default
  of one.
- Representative weights apply to request/passenger totals, modal shares,
  direct-distance totals, user-time sums, fares, tolls, subsidies, and offer
  counts.
- Per-request means use the same weights in numerator and denominator and
  remain unchanged for uniform `wrq`.
- Vehicle kilometres, utilization, fleet size, and other physical operator
  outputs remain unweighted.
- Standard customer/fleet distance ratios use kilometres throughout. The
  boarding-point aggregate retains metres at its interface and is converted
  once before these ratios and the trip-speed calculation. Both direct-route
  branches calculate trip speed as `distance_km / user_time_s * 3600`.
- PV average distance reads the `d_drive` offer field. Explicit legacy
  non-MoD operator rows do not index MoD attributes or invoke vehicle-only
  metrics; unsupported fleet values remain unavailable.

## `src/evaluation/multipleboardingpoints_eval.py`

### Representative boarding-point user statistics

- Direct and walking distances retain routing units (metres); times retain
  seconds. Aggregates and means use `rq_weight`, defaulting historical rows
  to one, with positive finite weight validation.
- `bp_sum_direct_distance` and `bp_sum_direct_tt` therefore have the same
  representative basis as standard user-distance and user-time sums.
  The fleet-distance denominator remains physical and unweighted.

## `src/evaluation/temporal.py`

### Finite time bins and separate overlap fractions

- `_bin_operator_stats` and `_bin_served_user_stats` use a shared half-open
  overlap calculation over finite, strictly increasing bin edges. They keep
  empty bins and copy input records without mutating the supplied edge list.
  Non-finite or non-positive-duration records do not contribute.
- Binned records contain `overlap_seconds` and `interval_weight`, where
  `interval_weight = overlap_seconds / bin_duration`. Active-count averages
  and utilization continue to use this time-bin fraction.
- `leg_fraction = overlap_seconds / leg_duration` allocates physical leg
  distance for VKT, speeds and distance-weighted occupancy. Driving/revenue
  speed denominators and revenue hours use actual overlap seconds.
- User `trip_fraction = overlap_seconds / request_to_dropoff_duration`
  supports fractional requests per vehicle revenue hour. Temporal user and
  vehicle statistics remain physical sampled quantities without `rq_weight`
  scaling. Representative standard user totals are a distinct measure.
- The entrypoint supplies the final finite bin edge, including runs shorter
  than one bin. Plot series extend to that edge, preserve empty gaps, and
  handle single-bin and zero-distance cases. Customer/revenue-hour results
  return complete time series rather than only the final customer value.

## `src/evaluation/tutorial_analysis.py`

### Waiting-time summary units

- `analyze_user_stats` converts request and pickup times to minutes once.
  Its descriptive statistics keep minute units and the unscaled sample count.

## `src/misc/globals.py`

### Configuration and output keys

- Added `wrq`, `mfd_exogenous_density_file`, and user-stat field
  `rq_weight` for representative traffic and demand accounting.
- `G_RQ_SELECTED_MODE_TT` names the `selected_mode_travel_time` result field
  in seconds.
- `G_MC_C_P_PV` names `private_vehicle_parking_fare`.
  `G_MC_ASC_MOD` names `mode_choice_asc_mod`.
- Global ASCs follow `mode_choice_asc_<mode>` for `pv`, `bike`, `pt`,
  `mod`, and `walk`; no distance-based ASC key is used.

## `src/README.md`

### Source-change overview and development-log references

- The English overview describes the runtime extensions relative to the
  branch's upstream base: network updates, MFD modes, traffic accounting,
  representative weights, multimodal choice, road pricing, destination
  gating, evaluation, and configuration interfaces.
- Static-mode documentation describes fixed MFD free-flow travel times and
  fallback base travel times for zones without an MFD.
- Detailed current runtime records are in `DEVELOPMENT_LOG_src.md`; complete
  project modifications and historical validation are in `DEVELOPMENT_LOG.md`.
  The removed source-directory development log is no longer a reading target.

## `src/DEVELOPMENT_LOG.md`

### Development-log consolidation

- The separate source-directory log was removed after its `NetworkBasic.py`
  and `TravelerModels.py` entries were consolidated into the repository-level
  `DEVELOPMENT_LOG.md`.

## `src/` comments and docstrings

### FleetPy-local documentation style

- Comments and docstrings in the modified runtime Python source files follow
  their module-local conventions. FleetPy methods use the `This method ...`
  form, and section separators match neighboring code.
- Tool directives such as `# noqa: E402` remain intact. These documentation
  changes do not alter executable statements.

## `src/infra/Zoning.py`

### Stable zone lookup and generic MFD interface

- `ZoneSystem` builds `node_zone_lookup` using the first row for each node.
  Nodes assigned to multiple distinct zones produce a warning; ordinary
  node-to-zone queries consistently return the first assignment.
- `get_zone_from_node` returns that scalar lookup value, or `-1` if absent.
  `get_zone_from_pos` uses the origin node of the supplied position.
- The base `get_mfd_average_speed` interface returns `None`, preserving
  original edge travel times until a concrete zone system supplies an MFD.
  Implemented MFD speeds must use network distance units per second.

## `src/fleetctrl/FleetControlBase.py`

### Generic request toll estimate

- `_estimate_request_road_toll(sim_time, prq)` queries the best direct
  passenger route and calls the attached zone system's generic
  `get_route_toll_cost`. The returned amount is an integer number of cents.
- Missing zoning, a missing toll interface, or an empty route yields zero.
- This estimates the passenger's direct-route toll rather than a pooled
  vehicle's realized detour toll. Scheduled PV-only pricing clears generic
  MoD coefficients, so that policy does not add a regulatory charge to MoD.

## `src/fleetctrl/BrokerAndExchangeFleetControl.py`, `src/fleetctrl/RPPFleetControl.py`, `src/fleetctrl/RidePoolingBatchAssignmentFleetcontrol.py`, `src/fleetctrl/RidePoolingBatchOptimizationFleetControlBase.py`, `src/fleetctrl/SemiOnDemandBatchAssignmentFleetcontrol.py`, and `src/fleetctrl/SoDZonalBatchAssignmentFleetcontrol.py`

### Toll-aware offers in supported fleet controllers

- Accepted offers add `_estimate_request_road_toll` to their existing fare
  calculation and retain the same amount separately under `G_OFFER_TOLL`.
- Existing additional offer attributes, including vehicle IDs, pickup
  intervals, walking distances, additional VMT, and zone information, are
  retained. Declined offers use the existing rejection paths.
- `PoolingIRSOnly` uses the same estimate and separate toll field in its
  accepted offers in addition to its network-refresh and gating behavior.

## `src/misc/init_modules.py`

### Request-model registration

- `get_src_request_modules` registers `BasicRequestDeclineToPV`,
  `PTUtilityRequest`, and `MultinomialLogitRequest` from
  `src/demand/TravelerModels.py`, making them selectable by configuration.
- `BasicRequestDeclineToPV` supplies the PV fallback for declined MoD offers.
  `PTUtilityRequest` is the earlier maximum-utility PT-versus-MoD model;
  `MultinomialLogitRequest` is the five-mode stochastic choice model.
