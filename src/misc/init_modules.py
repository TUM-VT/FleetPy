from __future__ import annotations

import importlib

import typing as tp
if tp.TYPE_CHECKING:
    from src.FleetSimulationBase import FleetSimulationBase
    from src.routing.road.NetworkBase import NetworkBase
    from src.fleetctrl.FleetControlBase import FleetControlBase
    from src.broker.BrokerBase import BrokerBase
    from src.offer.OfferBase import OfferBase
    from src.ptctrl.PTControlBase import PTControlBase
    from src.demand.TravelerModels import RequestBase
    from src.fleetctrl.repositioning.RepositioningBase import RepositioningBase
    from src.fleetctrl.charging.ChargingBase import ChargingBase
    from src.fleetctrl.pricing.DynamicPricingBase import DynamicPricingBase
    from src.fleetctrl.fleetsizing.DynamicFleetSizingBase import DynamicFleetSizingBase
    from src.fleetctrl.reservation.ReservationBase import ReservationBase
    from src.fleetctrl.pooling.batch.BatchAssignmentAlgorithmBase import BatchAssignmentAlgorithmBase
    from src.fleetctrl.forecast.ForecastZoneSystemBase import ForecastZoneSystemBase

# possibly load additional content from development content
try:
    dev_content = importlib.import_module("dev.misc.init_modules")
    print("Loading modules from development content.")
except ModuleNotFoundError:
    dev_content = None


# -------------------------------------------------------------------------------------------------------------------- #
# function to load class from specific module based on dictionary entries
def load_module(module_dict, module_str, module_type_str):
    tmp = module_dict.get(module_str)
    if tmp is not None:
        module_name, class_name = tmp
        sim_module = importlib.import_module(module_name)
        sim_class = getattr(sim_module, class_name)
        return sim_class
    else:
        raise IOError(f"{module_type_str} {module_str} is invalid!")

# -------------------------------------------------------------------------------------------------------------------- #
# function to get possibilties to load class from specific module
def get_src_simulation_environments():
    # FleetPy simulation environments
    sim_env_dict = {}  # str -> (module path, class name)
    sim_env_dict["BatchOfferSimulation"] = ("src.BatchOfferSimulation", "BatchOfferSimulation")
    sim_env_dict["DecoupledOfferSimulation"] = ("src.DecoupledOfferSimulation", "DecoupledOfferSimulation")
    sim_env_dict["RLBatchOfferSimulation"] = ("src.RLBatchOfferSimulation", "RLBatchOfferSimulation")
    sim_env_dict["ImmediateDecisionsSimulation"] = ("src.ImmediateDecisionsSimulation", "ImmediateDecisionsSimulation")
    sim_env_dict["BrokerDecision"] = ("src.BrokerSimulation", "BrokerDecisionSimulation")
    sim_env_dict["UserDecisionSimulation"] = ("src.BrokerSimulation", "UserDecisionSimulation")
    sim_env_dict["PreferredOperatorSimulation"] = ("src.BrokerSimulation", "PreferredOperatorSimulation")
    sim_env_dict["MATSim"] = ("src.coupling.MATSimEqasim.MATSimSimulationClass", "MATSimSimulationClass")
    sim_env_dict["SUMOcontrolledSim"] = ("src.coupling.SUMO.SUMOcontrolledSim", "SUMOcontrolledSim")
    # add development content
    if dev_content is not None:
        dev_sim_env_dict = dev_content.add_dev_simulation_environments()
        sim_env_dict.update(dev_sim_env_dict)
    return sim_env_dict

def get_src_routing_engines():
    # FleetPy routing engine options
    re_dict = {}  # str -> (module path, class name)
    re_dict["NetworkBasic"] = ("src.routing.road.NetworkBasic", "NetworkBasic")
    re_dict["NetworkImmediatePreproc"] = ("src.routing.road.NetworkImmediatePreproc", "NetworkImmediatePreproc")
    re_dict["NetworkBasicWithStore"] = ("src.routing.road.NetworkBasicWithStore", "NetworkBasicWithStore")
    re_dict["NetworkPartialPreprocessed"] = ("src.routing.road.NetworkPartialPreprocessed", "NetworkPartialPreprocessed")
    re_dict["NetworkBasicWithStoreCpp"] = ("src.routing.road.NetworkBasicWithStoreCpp", "NetworkBasicWithStoreCpp")
    re_dict["NetworkBasicCpp"] = ("src.routing.road.NetworkBasicCpp", "NetworkBasicCpp")
    re_dict["NetworkPartialPreprocessedCpp"] = ("src.routing.road.NetworkPartialPreprocessedCpp", "NetworkPartialPreprocessedCpp")
    re_dict["NetworkTTMatrix"] = ("src.routing.road.NetworkTTMatrix", "NetworkTTMatrix")
    re_dict["NetworkBasicWithStoreOnlineMatrixCpp"] = ("src.routing.road.NetworkBasicWithStoreOnlineMatrixCpp", "NetworkBasicWithStoreOnlineMatrixCpp")
    re_dict["NetworkBasicSumoCoupling"] = ("src.routing.road.NetworkBasicSumoCoupling", "NetworkBasicSumoCoupling")
    re_dict["NetworkBasicWithStoreCppSumoCoupling"] = ("src.routing.road.NetworkBasicWithStoreCppSumoCoupling", "NetworkBasicWithStoreCppSumoCoupling")
    # add development content
    if dev_content is not None:
        dev_re_dict = dev_content.add_dev_routing_engines()
        re_dict.update(dev_re_dict)
    return re_dict

def get_src_request_modules():
    # FleetPy request model options
    rm_dict = {}  # str -> (module path, class name)
    rm_dict["BasicRequest"] = ("src.demand.TravelerModels", "BasicRequest")
    rm_dict["SoDRequest"] = ("src.demand.SoDTravelerModels", "SoDRequest")
    rm_dict["UserUtilityRequest"] = ("src.demand.TravelerModels", "UserUtilityRequest")
    rm_dict["IndividualConstraintRequest"] = ("src.demand.TravelerModels", "IndividualConstraintRequest")
    rm_dict["PriceSensitiveIndividualConstraintRequest"] = ("src.demand.TravelerModels", "PriceSensitiveIndividualConstraintRequest")
    rm_dict["MasterRandomChoiceRequest"] = ("src.demand.TravelerModels", "MasterRandomChoiceRequest")
    rm_dict["SlaveRequest"] = ("src.demand.TravelerModels", "SlaveRequest")
    rm_dict["BasicParcelRequest"] = ("src.demand.TravelerModels", "BasicParcelRequest")
    rm_dict["SlaveParcelRequest"] = ("src.demand.TravelerModels", "SlaveParcelRequest")
    rm_dict["WaitingTimeSensitiveLinearDeclineRequest"] = ("src.demand.TravelerModels", "WaitingTimeSensitiveLinearDeclineRequest")
    rm_dict["BrokerDecisionRequest"] = ("src.demand.TravelerModels", "BrokerDecisionRequest")
    rm_dict["UserDecisionRequest"] = ("src.demand.TravelerModels", "UserDecisionRequest")
    rm_dict["PreferredOperatorRequest"] = ("src.demand.TravelerModels", "PreferredOperatorRequest")
    rm_dict["BasicIntermodalRequest"] = ("src.demand.TravelerModels", "BasicIntermodalRequest")
    # add development content
    if dev_content is not None:
        dev_rm_dict = dev_content.add_request_models()
        rm_dict.update(dev_rm_dict)
    return rm_dict
    
def get_src_fleet_control_modules():
    # FleetPy fleet control options
    op_dict = {}  # str -> (module path, class name)
    op_dict["PoolingIRSOnly"] = ("src.fleetctrl.PoolingIRSOnly", "PoolingInsertionHeuristicOnly")
    op_dict["PoolingIRSAssignmentBatchOptimization"] = ("src.fleetctrl.PoolingIRSBatchOptimization", "PoolingIRSAssignmentBatchOptimization")
    op_dict["RidePoolingBatchAssignmentFleetcontrol"] = ("src.fleetctrl.RidePoolingBatchAssignmentFleetcontrol", "RidePoolingBatchAssignmentFleetcontrol")
    # This controller admits requests before AM and inserts any remaining new requests in the same batch.
    op_dict["BatchAssignmentWithInsertionFleetControl"] = ("src.fleetctrl.BatchAssignmentWithInsertionFleetControl", "BatchAssignmentWithInsertionFleetControl")
    op_dict["BrokerExChangeCtrl"] = ("src.fleetctrl.BrokerAndExchangeFleetControl", "BrokerExChangeCtrl")
    op_dict["BrokerBaseCtrl"] = ("src.fleetctrl.BrokerAndExchangeFleetControl", "BrokerBaseCtrl")
    op_dict["BrokerDecisionCtrl"] = ("src.fleetctrl.BrokerAndExchangeFleetControl", "BrokerDecisionCtrl")
    op_dict["RPPFleetControlFullInsertion"] = ("src.fleetctrl.RPPFleetControl", "RPPFleetControlFullInsertion")
    op_dict["RPPFleetControlSingleStopInsertion"] = ("src.fleetctrl.RPPFleetControl", "RPPFleetControlSingleStopInsertion")
    op_dict["RPPFleetControlSingleStopInsertionGuided"] = ("src.fleetctrl.RPPFleetControl", "RPPFleetControlSingleStopInsertionGuided")
    op_dict["SemiOnDemandBatchAssignmentFleetcontrol"] = ("src.fleetctrl.SemiOnDemandBatchAssignmentFleetcontrol", "SemiOnDemandBatchAssignmentFleetcontrol")
    # add development content
    if dev_content is not None:
        dev_op_dict = dev_content.add_fleet_control_modules()
        op_dict.update(dev_op_dict)
    return op_dict

def get_src_broker_modules():
    # FleetPy broker options
    broker_dict = {}  # str -> (module path, class name)
    broker_dict["BrokerBasic"] = ("src.broker.BrokerBasic", "BrokerBasic")
    broker_dict["DecoupledOfferBroker"] = ("src.broker.DecoupledOfferBroker", "DecoupledOfferBroker")
    broker_dict["PTBroker"] = ("src.broker.PTBroker", "PTBroker")
    broker_dict["PTBrokerEI"] = ("src.broker.PTBrokerEI", "PTBrokerEI")
    broker_dict["PTBrokerPAYG"] = ("src.broker.PTBrokerPAYG", "PTBrokerPAYG")
    # add development content
    if dev_content is not None:
        dev_broker_dict = dev_content.add_broker_modules()
        broker_dict.update(dev_broker_dict)
    return broker_dict

def get_src_offer_modules():
    """Offer strategies available to pre-admission brokers."""
    return {"InsertionOffer": ("src.offer.InsertionOffer", "InsertionOffer")}

def get_src_pt_control_modules():
    # FleetPy pt control options
    ptc_dict = {}  # str -> (module path, class name)
    ptc_dict["PTControlBasic"] = ("src.ptctrl.PTControlBasic", "PTControlBasic")
    # add development content
    if dev_content is not None:
        dev_ptc_dict = dev_content.add_pt_control_modules()
        ptc_dict.update(dev_ptc_dict)
    return ptc_dict

def get_src_repositioning_strategies():
    repo_dict = {}  # str -> (module path, class name)
    repo_dict["PavoneFC"] = ("src.fleetctrl.repositioning.PavoneHailingFC", "PavoneHailingRepositioningFC")
    repo_dict["PavoneFCV2"] = ("src.fleetctrl.repositioning.PavoneHailingFC", "PavoneHailingV2RepositioningFC")
    repo_dict["DensityFrontiers"] = ("src.fleetctrl.repositioning.FrontiersDensityBasedRepositioning", "DensityRepositioning")
    repo_dict["AlonsoMoraRepositioning"] = ("src.fleetctrl.repositioning.AlonsoMoraRepositioning", "AlonsoMoraRepositioning")
    repo_dict["LinearHailingRebalancing"] = ("src.fleetctrl.repositioning.LinearHailingRebalancing", "LinearHailingRebalancing")
    repo_dict["FullSamplingRidePoolingRebalancingMultiStage"] = ("src.fleetctrl.repositioning.FullSamplingRidePoolingRebalancingMultiStage", "FullSamplingRidePoolingRebalancingMultiStage")
    repo_dict["FullSamplingRidePoolingRebalancingMultiStageReservation"] = ("src.fleetctrl.repositioning.FullSamplingRidePoolingRebalancingMultiStageReservation", "FullSamplingRidePoolingRebalancingMultiStageReservation")
    repo_dict["PavoneContinuous"] = ("src.fleetctrl.repositioning.PavoneContinuous", "PavoneContinuous")
    # add development content
    if dev_content is not None:
        dev_repo_dict = dev_content.add_repositioning_modules()
        repo_dict.update(dev_repo_dict)
    return repo_dict

def get_src_charging_strategies():
    # FleetPy charging options
    # TODO # adapt charging strategy names
    cs_dict = {}  # str -> (module path, class name)
    cs_dict["Threshold_PCI"] = ("src.fleetctrl.charging.Threshold", "ChargingThresholdPublicInfrastructure")
    # add development content
    if dev_content is not None:
        dev_cs_dict = dev_content.add_charging_strategy_modules()
        cs_dict.update(dev_cs_dict)
    return cs_dict

def get_src_dynamic_pricing_strategies():
    # FleetPy dynamic pricing options
    dp_dict = {}  # str -> (module path, class name)
    dp_dict["TimeBasedDP"] = ("src.fleetctrl.pricing.TimeBasedDP", "TimeBasedDP")
    dp_dict["UtilizationBasedDP"] = ("src.fleetctrl.pricing.UtilizationBasedDP", "UtilizationBasedDP")
    # add development content
    if dev_content is not None:
        dev_dp_dict = dev_content.add_dynamic_pricing_strategy_modules()
        dp_dict.update(dev_dp_dict)
    return dp_dict

def get_src_dynamic_fleet_sizing_strategies():
    # FleetPy dynamic fleet sizing options
    dfs_dict = {}  # str -> (module path, class name)
    dfs_dict["TimeBasedFS"] = ("src.fleetctrl.fleetsizing.TimeBasedFS", "TimeBasedFS")
    dfs_dict["UtilizationBasedFS"] = ("src.fleetctrl.fleetsizing.UtilizationBasedFS", "UtilizationBasedFS")
    # add development content
    if dev_content is not None:
        dev_dfs_dict = dev_content.add_dynamic_fleetsizing_strategy_modules()
        dfs_dict.update(dev_dfs_dict)
    return dfs_dict

def get_src_reservation_strategies():
    # FleetPy reservation control strategy options
    res_dict = {}  # str -> (module path, class name)
    res_dict["RollingHorizon"] = ("src.fleetctrl.reservation.RollingHorizon", "RollingHorizonReservation")
    res_dict["RollingHorizonNoGuarantee"] = ("src.fleetctrl.reservation.RollingHorizonNoGuarantee", "RollingHorizonNoGuarantee")
    res_dict["ContinuousBatchRevelationReservation"] = ("src.fleetctrl.reservation.ContinuousBatchRevelationReservation", "ContinuousBatchRevelationReservation")
    # add development content
    if dev_content is not None:
        dev_res_dict = dev_content.add_reservation_strategy_modules()
        res_dict.update(dev_res_dict)
    return res_dict

def get_src_ride_pooling_batch_optimizers():
    # FleetPy ride pooling optimization strategy options
    rbo_dict = {}  # str -> (module path, class name)
    rbo_dict["AlonsoMora"] = ("src.fleetctrl.pooling.batch.AlonsoMora.AlonsoMoraAssignment", "AlonsoMoraAssignment")
    rbo_dict["InsertionHeuristic"] = ("src.fleetctrl.pooling.batch.InsertionHeuristic.BatchInsertionHeuristicAssignment", "BatchInsertionHeuristicAssignment")
    rbo_dict["SimonettoAssignment"] = ("src.fleetctrl.pooling.batch.Simonetto.SimonettoAssignment", "SimonettoAssignment")
    rbo_dict["ZonalInsertionHeuristic"] = (
    "src.fleetctrl.pooling.batch.InsertionHeuristic.BatchZonalInsertionHeuristicAssignment",
    "BatchZonalInsertionHeuristicAssignment")
    # add development content
    if dev_content is not None:
        dev_rbo_dict = dev_content.add_ride_pooling_batch_optimizer_modules()
        rbo_dict.update(dev_rbo_dict)
    return rbo_dict

def get_src_forecast_models():
    # FleetPy forecast strategy options
    fc_dict = {}  # str -> (module path, class name)
    fc_dict["perfect"] = ("src.fleetctrl.forecast.PerfectForecastZoning", "PerfectForecastZoneSystem")
    fc_dict["perfect_dist"] = ("src.fleetctrl.forecast.PerfectForecastZoning", "PerfectForecastDistributionZoneSystem")
    fc_dict["myopic"] = ("src.fleetctrl.forecast.MyopicForecastZoneSystem", "MyopicForecastZoneSystem")
    fc_dict["perfect_o_random_d"] = ("src.fleetctrl.forecast.PerfectORandomDForecast", "PerfectORandomDForecast")
    fc_dict["perfect_o_myopic_d"] = ("src.fleetctrl.forecast.PerfectOMyopicDForecast", "PerfectOMyopicDForecast")
    fc_dict["aggregate_o_and_d"] = ("src.fleetctrl.forecast.AggForecastZoning", "AggForecastZoneSystem")
    fc_dict["perfect_trips"] = ("src.fleetctrl.forecast.AggForecastZoning", "AggForecastZoneSystem")
    fc_dict["aggregate_o_to_d"] = ("src.fleetctrl.forecast.ODForecastZoneSystem", "ODForecastZoneSystem")
    fc_dict["MATSimIterationForecast"] = ("src.fleetctrl.forecast.MATSimIterationForecast", "MATSimIterationForecast")
    # add development content
    if dev_content is not None:
        dev_fc_dict = dev_content.add_forecast_models()
        dev_fc_dict.update(dev_fc_dict)
    return fc_dict

# -------------------------------------------------------------------------------------------------------------------- #
# functions for the different modules
def load_simulation_environment(scenario_parameters) -> FleetSimulationBase:
    """This function returns the simulation environment module.

    :param scenario_parameters: scenario parameters with 'sim_env' attribute
    :return: FleetSimulation instance
    """
    sim_env_str = scenario_parameters.get("sim_env")
    # FleetPy simulation environments
    sim_env_dict = get_src_simulation_environments()
    # load simulation environment instance
    sim_env_class = load_module(sim_env_dict, sim_env_str, "Simulation environment")
    return sim_env_class(scenario_parameters)


def load_routing_engine(network_type, network_dir, network_dynamics_file_name=None) -> NetworkBase:
    """ This function loads the specific network defined in the config file
    routing_engine.add_init() is not called here! (TODO!?)
    :param network_type: str network_type defined by G_NETWORK_TYPE in config
    :param network_dir: path to corresponding network folder
    :param network_dynamics_file_name: name of network dynamic file to load
    :return: routing engine obj
    """
    # FleetPy routing engine options
    re_dict = get_src_routing_engines()
    # load routing engine instance
    re_class = load_module(re_dict, network_type, "Network module")
    return re_class(network_dir, network_dynamics_file_name=network_dynamics_file_name)


def load_request_module(rq_type_string) -> RequestBase:
    """This function initiates the required fleet control module and returns the Request class, which can be used
    to generate a fleet control instance.

    :param rq_type_string: string that determines which request type should be used
    :return: Request class
    """
    # FleetPy request model options
    rm_dict = get_src_request_modules()
    # get request class
    return load_module(rm_dict, rq_type_string, "Request module")


def load_fleet_control_module(op_fleet_control_class_string) -> FleetControlBase:
    """This function initiates the required fleet control module and returns the FleetControl class, which can be used
    to generate a fleet control instance.

    :param op_fleet_control_class_string: string that determines which fleet control should be used
    :return: FleetControl class
    """
    # FleetPy fleet control options
    op_dict = get_src_fleet_control_modules()
    # get fleet control class
    return load_module(op_dict, op_fleet_control_class_string, "Fleet control module")


def load_broker_module(broker_type) -> BrokerBase:
    """This function initiates the required broker module and returns the Broker class, which can be used
    to generate a broker instance.

    :param broker_type: string that determines which broker should be used
    :return: Broker class
    """
    # FleetPy broker options
    broker_dict = get_src_broker_modules()
    # get broker class
    return load_module(broker_dict, broker_type, "Broker module")


def load_offer_module(offer_type) -> type[OfferBase]:
    """Load an operator's initial offer strategy."""
    return load_module(get_src_offer_modules(), offer_type, "Offer module")

def load_pt_control_module(pt_control_type) -> PTControlBase:
    """This function initiates the required pt control module and returns the PTControl class, which can be used
    to generate a pt operator instance.

    :param pt_control_type: string that determines which pt control should be used
    :return: PTControl class
    """
    # FleetPy pt control options
    ptc_dict = get_src_pt_control_modules()
    # get pt control class
    return load_module(ptc_dict, pt_control_type, "PT control module")

def load_repositioning_strategy(op_repo_class_string) -> RepositioningBase:
    """This function chooses the repositioning module that should be loaded.

    :param op_repo_class_string: string that determines which repositioning strategy will be used
    :return: Repositioning class
    """
    # FleetPy repositioning options
    repo_dict = get_src_repositioning_strategies()
    # get repositioning class
    return load_module(repo_dict, op_repo_class_string, "Repositioning module")


def load_charging_strategy(op_charging_class_string) -> ChargingBase:
    """This function chooses the charging strategy module that should be loaded.

    :param op_charging_class_string: string that determines which charging strategy will be used
    :return: Charging class
    """
    # FleetPy charging options
    cs_dict = get_src_charging_strategies()
    # get charging strategy class
    return load_module(cs_dict, op_charging_class_string, "Charging strategy module")


def load_dynamic_pricing_strategy(op_pricing_class_string) -> DynamicPricingBase:
    """This function chooses the dynamic pricing strategy module that should be loaded.

    :param op_pricing_class_string:  string that determines which strategy will be used
    :return: DynamicPricing class
    """
    # FleetPy dynamic pricing options
    dp_dict = get_src_dynamic_pricing_strategies()
    # get pricing strategy class
    return load_module(dp_dict, op_pricing_class_string, "Dynamic pricing module")


def load_dynamic_fleet_sizing_strategy(op_fleetsizing_class_string) -> DynamicFleetSizingBase:
    """This function chooses the dynamic fleetsizing strategy module that should be loaded.

    :param op_fleetsizing_class_string: string that determines which strategy will be used
    :return: DynamicFleetSizing class
    """
    # FleetPy dynamic fleet sizing options
    dfs_dict = get_src_dynamic_fleet_sizing_strategies()
    # get fleet sizing strategy class
    return load_module(dfs_dict, op_fleetsizing_class_string, "Dynamic fleet sizing module")


def load_reservation_strategy(op_reservation_class_string) -> ReservationBase:
    """This function chooses the strategy to treat reservation requests that should be loaded
    :param op_reservation_class_string: string that determines the reservation strategy
    :return: Reservation class
    """
    # FleetPy reservation control strategy options
    res_dict = get_src_reservation_strategies()
    # get reservation strategy class
    return load_module(res_dict, op_reservation_class_string, "Reservation handling module")


def load_ride_pooling_batch_optimizer(op_batch_optimizer_string) -> BatchAssignmentAlgorithmBase:
    """ this function loads the optimizer for solving the ride-pooling assignment problem
    :param op_batch_optimizer_string: string determining the optimizer
    :return: RidePoolingBatchOptimizationClass
    """
    # FleetPy ride pooling optimization strategy options
    rbo_dict = get_src_ride_pooling_batch_optimizers()
    # get ridepooling batch optimizer class
    return load_module(rbo_dict, op_batch_optimizer_string, "Ridepooling batch optimizer module")

def load_forecast_model(fc_model_string) -> ForecastZoneSystemBase:
    """ this function loads the demand forecast model used for example within the repositioning moduel
    :param op_batch_optimizer_string: string determining the optimizer
    :return: RidePoolingBatchOptimizationClass
    """
    # FleetPy ride pooling optimization strategy options
    fc_dict = get_src_forecast_models()
    # get ridepooling batch optimizer class
    return load_module(fc_dict, fc_model_string, "Demand forecast module")
