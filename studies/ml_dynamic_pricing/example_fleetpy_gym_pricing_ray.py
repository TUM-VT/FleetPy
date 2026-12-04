"""Request-level PPO pricing with FleetPy and Ray RLlib."""
import sys
from pathlib import Path
from uuid import uuid4

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
import ray
from ray import tune
from pathlib import Path
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.misc.config import ConstantConfig, ScenarioConfig
from src.misc.globals import *
from src.ml_gym.FleetPyGymInterface import FleetPyGym
from src.ml_gym.hooks_manager import Events
from src.ml_gym.Observers.fleet_control import ImmediateInsertionCandidatePlansObserver, CurrentIdleVehicleObserver, UserResponseObserver
from src.ml_gym.Observers.forecast import FutureRequestsObserver, VehicleFutureIdlePosition
from src.ml_gym.Observers.zones import TravelTimeMatrixObserver
from src.ml_gym.Actors.fleet_control import ImmediateVehPlanSelector
from custom_rl_module import FleetPyPPOModule

N = 20
CANDIDATE_FEATURES = ['pickup_delay', 'pickup_distance', 'remaining_capacity', 'time_till_idle',
                      'delta_plan_distance', 'delta_plan_user_times', 'plan_delta_distance_cost']
CANDIDATE_MAX_VALUES = [600, 10 * 1000, 4, 3 * 3600,
                        25 * 1000, 60 * 60, 500]


class PricingCandidateObserver(ImmediateInsertionCandidatePlansObserver):
    def observe(self, fleetpy_module, event, **kwargs):
        obs = super().observe(fleetpy_module, event, **kwargs)
        p = obs['plans']
        plans = kwargs['candidate_plans'][obs['rid']]
        p['time_till_idle'], p['idle_zone'] = [], []
        for vid in p['vid']:
            veh_plan = plans[vid][0]
            last_stop = veh_plan.list_plan_stops[-1]
            p['time_till_idle'].append(last_stop.get_planned_arrival_and_departure_time()[1] - obs['sim_time'])
            p['idle_zone'].append(self.zone_system.get_zone_from_pos(last_stop.get_pos()))
        return obs

class FleetPyPricingRL(FleetPyGym):
    def __init__(self, config):
        path = Path(config['constant_cfg_path']).resolve()
        cfg = ConstantConfig(str(path)) + ScenarioConfig(config['var_cfg_path'])[config.get('scenario_index', 0)]
        cfg.setdefault(G_STUDY_NAME, path.parents[1].name)
        super().__init__(cfg)

        self.invalid_action_penalty = config["invalid_action_penalty"]  # cents per index deviation
        self.fleet_size = sum(cfg[G_OP_FLEET].values())
        dirs = get_directory_dict(cfg, [cfg])
        zone_dir = dirs.get('op_0', {}).get(G_DIR_ZONES) or dirs[G_DIR_ZONES]
        zones = pd.read_csv(Path(zone_dir) / 'node_zone_info.csv', usecols=[G_ZONE_ZID])[G_ZONE_ZID]
        self.zones = sorted(zones[zones >= 0].unique())
        self.zone_index = {z: i for i, z in enumerate(self.zones)}
        self.nr_zones = Z = len(self.zones)
        self.horizons = config.get('forecast_horizons', [config.get('forecast_horizon', 1800)])
        H = len(self.horizons)
        F = len(CANDIDATE_FEATURES)

        # Action space
        self.mode = config.get('mode', 'joint')
        discount_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_space = discount_space
        if self.mode == 'joint':
            self.action_space = spaces.Tuple((spaces.Discrete(N), discount_space))
        if self.mode == 'fixed':
            self.action_space = spaces.Discrete(1)

        # Observation space: zone index Z represents an unknown or padded zone.
        self.observation_space = spaces.Dict({
            # Simulation time, OD distance, OD travel time, nominal fare
            'request': spaces.Box(0, np.inf, (4,), np.float32),

            # Request origin and destination zone indices
            'origin': spaces.Discrete(Z + 1),
            'destination': spaces.Discrete(Z + 1),

            # Incremental cost, incremental distance, incremental user travel time,
            # pickup delay, direct pickup travel time, pickup distance,
            # remaining passenger capacity, planned idle time
            'candidates': spaces.Box(-np.inf, np.inf, (N, F), np.float32),

            # Valid candidate indicator and future idle zone per candidate
            'candidate_mask': spaces.MultiBinary(N),
            'candidate_idle_zones': spaces.MultiDiscrete(np.full(N, Z + 1, dtype=np.int64)),

            # Features and future idle zone of the conventional best candidate
            'best_candidate': spaces.Box(-np.inf, np.inf, (F,), np.float32),
            'best_idle_zone': spaces.Discrete(Z + 1),

            # Current idle vehicles, followed by four features per forecast horizon:
            # forecast origins, forecast destinations, future idle vehicles, demand/supply ratio
            'zones': spaces.Box(0, np.inf, (Z, 1 + 4 * H), np.float32),

            # Directed inter-zonal travel times in seconds and distances in metres
            'travel_times': spaces.Box(0, np.inf, (Z, Z), np.float32),
            'travel_distances': spaces.Box(0, np.inf, (Z, Z), np.float32),
        })

        self.run_name = f'{cfg[G_SCENARIO_NAME]}_{self.mode}_{uuid4().hex[:8]}'
        self.episode = 0
        self.log_dir = Path(config.get('log_dir', 'pricing_logs'))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.records = []

        # Register named observers
        event = Events.BEFORE_IMMEDIATE_OFFER
        self.candidate_observer = PricingCandidateObserver(additional_plan_info=True)
        self.register_observer(event, self.candidate_observer, name='candidates')
        self.register_observer(event, CurrentIdleVehicleObserver(aggregate_by_zone=True), name='idle')
        self.register_observer(event, VehicleFutureIdlePosition(aggregate_by_zone=True), name='future_idle')
        self.register_observer(Events.AFTER_NETWORK_UPDATE_STEP, TravelTimeMatrixObserver(zone_order=self.zones), name='zones')
        self.register_observer(Events.AFTER_USER_DECISION, UserResponseObserver(), name='user_response')

        for h in self.horizons:
            self.register_observer(event, FutureRequestsObserver(h), name=f'demand_{h}')

        self.register_actor(event, ImmediateVehPlanSelector(), observe_all_events=True)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self.episode += 1
        self.records = []
        self.scenario_parameters[G_SCENARIO_NAME] = f'{self.run_name}_{self.episode:04d}'
        return super().reset(seed=seed, options=options)

    def translate_observation(self, obs):
        candidate_obs = obs['candidates']
        idle_obs = obs['idle']
        future_idle_obs = obs['future_idle']
        zone_obs = obs['zones']
        sim_time = candidate_obs['sim_time']

        Z = self.nr_zones

        # Request information
        request = np.array([sim_time, candidate_obs['od_distance'], candidate_obs['od_travel_time'],
                            candidate_obs['nominal_fare']], dtype=np.float32)
        origin = self.zone_index.get(candidate_obs['req_origin_zone'], Z)
        destination = self.zone_index.get(candidate_obs['req_dest_zone'], Z)

        # Candidate vehicles
        df = pd.DataFrame(candidate_obs['plans'])
        self.best = df.sort_values(['delta_cfv', 'vid']).iloc[0]
        self.candidates = df.sort_values(['delta_plan_distance', 'vid']).head(N).reset_index(drop=True)
        n = len(self.candidates)

        candidates = np.zeros((N, len(CANDIDATE_FEATURES)), dtype=np.float32)
        candidates[:n] = self.candidates[CANDIDATE_FEATURES].to_numpy(dtype=np.float32) / CANDIDATE_MAX_VALUES

        candidate_mask = np.zeros(N, dtype=np.int8)
        candidate_mask[:n] = 1

        candidate_idle_zones = np.full(N, Z, dtype=np.int64)
        candidate_idle_zones[:n] = [self.zone_index.get(z, Z) for z in self.candidates['idle_zone']]

        best_candidate = self.best[CANDIDATE_FEATURES].to_numpy(dtype=np.float32) / CANDIDATE_MAX_VALUES
        best_idle_zone = self.zone_index.get(self.best['idle_zone'], Z)

        # Current idle vehicles per zone
        idle = idle_obs['zone_to_current_idle_vehicles']
        current_idle = np.array([len(idle.get(z, [])) for z in self.zones], dtype=np.float32)

        # Zone-based demand and supply features
        zone_features = [current_idle / self.fleet_size]
        future_idle = future_idle_obs['zone_to_future_idle_vehicles']

        for h in self.horizons:
            demand = obs[f'demand_{h}']
            origins = np.array([demand['zone_to_forecasted_departure'].get(z, 0) for z in self.zones])
            destinations = np.array([demand['zone_to_forecasted_arrivals'].get(z, 0) for z in self.zones])
            future = np.array([sum(t <= sim_time + h for _, t in future_idle.get(z, [])) for z in self.zones])
            ratio = origins / (1 + current_idle + future)
            zone_features.extend([origins / 1000 , destinations / 1000, future / 10000, ratio])

        # Normalize TT and Dist Matrices
        zone_obs["dist_matrix"] = zone_obs["dist_matrix"].copy() / zone_obs["dist_matrix"] .max()
        zone_obs["tt_matrix"] = zone_obs["tt_matrix"].copy() / (4 * zone_obs["tt_matrix"].max())

        return {
            'request': request,
            'origin': origin,
            'destination': destination,
            'candidates': candidates,
            'candidate_mask': candidate_mask,
            'candidate_idle_zones': candidate_idle_zones,
            'best_candidate': best_candidate,
            'best_idle_zone': best_idle_zone,
            'zones': np.column_stack(zone_features).astype(np.float32),
            'travel_times': np.asarray(zone_obs['tt_matrix'], dtype=np.float32),
            'travel_distances': np.asarray(zone_obs['dist_matrix'], dtype=np.float32),
        }

    def decode_action(self, obs, action):
        candidate_obs = obs['candidates']
        cfg, nominal = self.scenario_parameters, candidate_obs['nominal_fare']
        lo, hi = nominal * (1 - cfg[G_AR_MIN_NOM]), nominal * (1 + cfg[G_AR_MAX_NOM])

        index, discount = action if self.mode == 'joint' else (-1, action)
        index = int(index)
        discount = float(np.clip(np.asarray(discount).item(), 0.0, 1.0))

        invalid = self.mode == 'joint' and index >= len(self.candidates)
        row = self.candidates.iloc[index] if self.mode == 'joint' and not invalid else self.best

        index_offset = 0
        if invalid:
            row = self.candidates.sort_values(['delta_cfv', 'vid']).iloc[0]
            index_offset = index - len(self.candidates) + 1

        fare = float(self.best['fare']) if self.mode == 'fixed' else hi - discount * (hi - lo)
        discount = None if self.mode == 'fixed' else discount
        rid, vid = candidate_obs['rid'], int(row['vid'])

        self.transition = dict(
            rid=rid, sim_time=candidate_obs['sim_time'], nominal_fare=nominal, min_fare=lo, max_fare=hi, fare=fare,
            discount=discount, cost=float(row['plan_delta_distance_cost']),
            best_cost=float(self.best['plan_delta_distance_cost']), selected_cfv=float(row['delta_cfv']),
            best_cfv=float(self.best['delta_cfv']), invalid_index=int(invalid), index=index, index_deviation=index_offset
        )

        return rid, vid, fare

    def reward(self, observation, action, actor_type):
        accepted = observation['user_response']['user_decision'] >= 0
        profit = self.transition['fare'] - self.transition['cost'] if accepted else 0.0
        penalty = self.invalid_action_penalty * self.transition['index_deviation']
        reward = (profit - penalty) / 100

        self.transition.update(accepted=bool(accepted), incremental_profit_cent=profit, penalty=penalty, reward=reward)
        self.records.append(self.transition.copy())
        return float(reward)

    def step(self, action):
        decoded = self.decode_action(self.last_observation, action)
        self._hook_manager.send_actor_response(0, decoded)
        observation, actor_type, done = self._poll_for_observation(process_id=0)
        reward = self.reward(observation, decoded, actor_type)
        self.last_reward = reward

        if done:
            df = pd.DataFrame(self.records).round(2)
            df.to_csv(self.log_dir / f'{self.run_name}_{self.episode:04d}.csv', index=False)
            self.on_fleetpy_sim_end()
            translated = self.translate_observation(observation)
        else:
            self.last_observation = observation
            translated = self.translate_observation(observation)

        return translated, reward, done, False, self.transition.copy()


def initialize_worker():
    import sys
    fleetpy_path = str(Path(__file__).resolve().parents[2])
    sys.path.insert(0, fleetpy_path)
    print(f"Initializing environment on worker. Added path {fleetpy_path}")

if __name__ == '__main__':
    env_config = {
        'constant_cfg_path': str(Path('scenarios/constant_config.yaml').resolve()),
        'var_cfg_path': str(Path('scenarios/var_cfg.csv').resolve()),
        'scenario_index': 0,
        'mode': 'joint',  # joint, pricing or fixed
        'forecast_horizon': 900,
        'invalid_action_penalty': 500,  # cents per index deviation
        'log_dir': 'pricing_logs',
    }

    model_config = {'embedding_dim': 32, 'hidden_dim': 64}

    iterations = 300
    num_parallel = 5
    train_batch_size = 256 * num_parallel
    minibatch_size = 256
    rollout_fragment_length = 256

    if env_config['mode'] == 'fixed':
        env = FleetPyPricingRL(env_config)
        env.reset()
        done = False
        while not done:
            _, _, done, _, _ = env.step(0)

    else:
        ray.init(runtime_env={'worker_process_setup_hook': initialize_worker,})

        module_spec = RLModuleSpec(module_class=FleetPyPPOModule, model_config=model_config)

        config = PPOConfig()
        config.framework('torch')
        config.api_stack(enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True)
        config.environment(FleetPyPricingRL, env_config=env_config, disable_env_checking=True,
                           normalize_actions=True, clip_actions=True)
        config.rl_module(rl_module_spec=module_spec)
        config.training(train_batch_size_per_learner=train_batch_size, minibatch_size=minibatch_size,
                        lr =  1e-4, gamma=0.992, lambda_=0.99
                        )
        config.learners(num_learners=0)
        config.env_runners(num_env_runners=0, num_envs_per_env_runner=1, rollout_fragment_length=rollout_fragment_length,
                           batch_mode="truncate_episodes", compress_observations=True)
        config.resources(num_gpus=0, num_cpus_for_main_process=6, num_cpus_per_worker=1)

        algo = config.build()
        for _ in range(iterations):
            print(algo.train().get('env_runners', {}))

        # tuner = tune.Tuner("PPO", param_space=config.to_dict(),
        #                    tune_config=tune.TuneConfig(num_samples=1,),
        #                    run_config=tune.RunConfig(
        #                         name=f"FleetPyPricing_{env_config['mode']}",
        #                         storage_path=str(Path('ray_results').resolve()),
        #                         stop={'training_iteration': iterations},
        #                         checkpoint_config=tune.CheckpointConfig(
        #                             checkpoint_frequency=5,
        #                             checkpoint_at_end=True,
        #                         ),
        #                         verbose=1,
        #                     ),
        # )
        #
        # results = tuner.fit()
        # print("Checkpoint:", results[0].checkpoint)
        # ray.shutdown()

