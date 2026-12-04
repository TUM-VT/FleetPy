from __future__ import annotations
from enum import Enum
from collections import defaultdict
from queue import Queue, Empty
import logging
from typing import List, TYPE_CHECKING
if TYPE_CHECKING:
    from src.ml_gym.Observers import AbstractObserver
    from src.ml_gym.Actors import AbstractActor

LOG = logging.getLogger(__name__)

class Events(Enum):
    ML_OBSERVE = "ml_observe",
    ML_ACTION = "ml_action",
    OBSERVE_FLEET_STATE_AFTER_RECEIVING_STATUS_UPDATE = "observe_fleet_state_after_receiving_status_update", # this event is triggered after the fleetcontrol received a new status update of its vehicle and is about to trigger its optimization
    OBSERVE_BEFORE_REPOSITIONING = "observe_bevore_repositioning" # this event is triggered directly before the repositioning algorithm would calculate new repositioning trips
    BEFORE_IMMEDIATE_OFFER = "before_immediate_offer"
    AFTER_USER_DECISION = "after_user_decision"
    AFTER_NETWORK_UPDATE_STEP = "after_network_update_step"
    AFTER_FLEET_UPDATE = "after_fleet_update"

class HookManager:

    def __init__(self, in_out_queue_dict: dict[int, tuple[Queue, Queue]] = None):
        """ The HookManager manages the communication of multiple observations and actors at different locations within
        the FleetPy simulation. It is done using specific observers and actors assigned to different events.

        :param in_out_queue_dict: if multiple FleetPy processes are run in parallel or if the FleetPy simulation is run
        in a separate thread, then this parameter is used to provide queues used for communicating between main and
        slave processes. The terminology "in" and "out" queue is from the perspective of slave process, i.e., "out"
        queue is used by slave to send data outside to master and "in" queue for recieving the data by slave.
        """

        self._hooks: dict[Events, list[Hook]] = {} # event_name -> list of hooks
        self._hooks_by_id: dict[int, Hook] = {}
        self._hook_id_count = 0
        # Process id is only used in case of multiple process
        self._process_id = None
        # process id -> (in_queue, out_queue)
        self._in_out_queue_dict : dict[int, tuple[Queue, Queue]] = in_out_queue_dict
        self._observer_names: dict[AbstractObserver, str] = {}
        self._latest_observations: dict[str, dict] = {}

    def set_process_id(self, process_id):
        """ Set the process id for the slave process to identify correct communication queue """
        self._process_id = process_id

    def notify_simulation_end(self, process_id):
        out_queue = self._in_out_queue_dict[process_id][1]
        out_queue.put((process_id, "sim_ended", None, self._latest_observations.copy()))

    def __create_new_hook(self, event: Events):
        new_hook = Hook(event, self._hook_id_count)
        self._hooks[event] = [new_hook]
        self._hooks_by_id[self._hook_id_count] = new_hook
        self._hook_id_count += 1
        return new_hook

    def __remove_hook(self, event, hook):
        del self._hooks_by_id[hook.get_hook_id()]
        self._hooks[event].remove(hook)

    def _get_all_hooks_details(self, event: Events = None):
        observers_dict = defaultdict(list)
        actors_dict = defaultdict(list)
        hook_list = self._hooks.values() if event is None else self._hooks[event]
        for hook in hook_list:
            observers_list, actors_list = hook.get_observes_actors()
            for observer in observers_list:
                observers_dict[observer].append(hook)
            for actor in actors_list:
                actors_dict[actor].append(hook)
        return dict(observers_dict), dict(actors_dict)

    def add_observer(self, event: Events, observer: AbstractObserver, name: str = None):
        registered_name = self._observer_names.get(observer)
        name = name or registered_name or type(observer).__name__

        if registered_name is not None and registered_name != name:
            raise ValueError(f"Observer already registered as '{registered_name}'")

        if name in self._observer_names.values() and registered_name != name:
            raise ValueError(f"Observer name '{name}' already exists")

        self._observer_names[observer] = name
        if event not in self._hooks:
            self.__create_new_hook(event)
        for hook in self._hooks[event]:
            hook.add_observer(observer, name)

    def add_actor(self, event: Events, actor: AbstractActor, observe_all_events: bool = False):
        if event not in self._hooks:
            self.__create_new_hook(event)
        for hook in self._hooks[event]:
            hook.add_actor(actor, observe_all_events)

    def couple_actors_to_observers(self, event: Events, actors: List[AbstractActor], observers: List[AbstractObserver]):
        """ Limits the given actors to the given observers. The rest of the actors will continue to recieve
        observations from all observers, unless they are previously limited to specific observers. """

        if len(actors) == 0 or len(observers) == 0:
            LOG.info("Empty actors or observers list provided for coupling.")
            return False

        current_observers_dict, current_actors_dict = self._get_all_hooks_details(event)
        hooks_for_removal = set()
        marked_observers = set()
        for actor in actors:
            if actor in current_actors_dict:
                for associated_hook in current_actors_dict[actor]:
                    hook_observers, hook_actors = associated_hook.get_observes_actors()
                    # Remove the hook and mark the lost observers if the hook only contains the coupling actors
                    if len(set(actors).difference(hook_actors)) == 0:
                        hooks_for_removal.add(associated_hook)
                        marked_observers.update(associated_hook.get_observes_actors()[0])

        # TODO: some scenarios with "lone" observes should also be taken into account before removing the hook
        for hook in hooks_for_removal:
            self.__remove_hook(event, hook)

        new_hook = self.__create_new_hook(event)
        for observer in observers:
            new_hook.add_observer(observer, self._observer_names[observer])
        for actor in actors:
            new_hook.add_actor(actor, False)

    def clear_observations(self):
        self._latest_observations.clear()

    def trigger(self, event: Events, fleetpy_module, **kwargs):
        in_queue, out_queue = self._in_out_queue_dict[self._process_id] if self._process_id is not None else (None, None)
        if event in self._hooks:
            for h in self._hooks[event]:
                new_observations = h.on_event(event, fleetpy_module, self._latest_observations, self._process_id,
                                              in_queue, out_queue, **kwargs)
                self._latest_observations.update(new_observations)

    def reply_to_slave_processes(self, block=False, timeout_per_process = None):
        """ Uses the actor object of the master process to the reply to actors of all slave processes """

        for process_id, (in_queue, out_queue) in self._in_out_queue_dict.items():
            try:
                recv_process_id, hook_id, actor_type, observations = out_queue.get(block, timeout_per_process)
                assert recv_process_id == process_id, (f"Message recieved from a process id {recv_process_id} than "
                                                       f"the expected process id {process_id}")
                response = self._hooks_by_id[hook_id].get_actor_response(actor_type, observations, process_id)
                in_queue.put(response)
            except Empty:
                pass

    def get_observations(self, process_id, block=True, timeout=None):
        out_queue = self._in_out_queue_dict[process_id][1]
        process_id, hook_id, actor_type, observations = out_queue.get(block, timeout)
        # If the hook_id is "sim_ended", it means that message is sent via the notify_simulation_end method and
        # the simulation has ended, so we set done to True
        done = hook_id == "sim_ended"
        return observations, actor_type, done

    def send_actor_response(self, process_id, action):
        in_queue = self._in_out_queue_dict[process_id][0]
        in_queue.put(action)


class Hook:
    def __init__(self, event: Events, hook_id: int):
        self._observers: dict[str, AbstractObserver] = {}
        self._actors: list[AbstractActor] = []
        self._all_events_actors: set[AbstractActor] = set()
        self._event = event
        self._hook_id = hook_id

    def get_observes_actors(self):
        return list(self._observers.values()), self._actors

    def get_hook_id(self):
        return self._hook_id

    def get_actor_response(self, actor_type: str, observations: dict, process_id: int):
        """ This method is specific to get the actor responses from master process in case of multiprocessing """
        for actor in self._actors:
            if type(actor) == actor_type:
                return actor.compute_action(observations, process_id)
        raise AssertionError(f"The actor {actor_type} for hook id {self._hook_id} was not found. Make sure you are "
                             f"using multiprocessing, otherwise this method should not have been called.")

    def on_event(self, event, fleetpy_module, other_observations = None,  process_id = None, in_queue: Queue = None, out_queue: Queue=None, **kwargs):
        if event != self._event:
            return

        new_obs = {name: observer.observe(fleetpy_module, event, **kwargs) for name, observer in self._observers.items()}
        extended_obs = new_obs
        if len(self._all_events_actors) > 0 and other_observations is not None:
            extended_obs = other_observations.copy()
            extended_obs.update(new_obs)

        for actor in self._actors:
            obs = extended_obs if actor in self._all_events_actors else new_obs
            actor._act(obs, fleetpy_module, self._hook_id, process_id, in_queue, out_queue, **kwargs)
        return new_obs

    def add_observer(self, observer: AbstractObserver, name: str):
        if name in self._observers and self._observers[name] is not observer:
            raise ValueError(f"Observer name '{name}' already exists")
        self._observers[name] = observer

    def add_actor(self, actor: AbstractActor, all_events: bool):
        if actor is not self._actors:
            self._actors.append(actor)
            if all_events:
                self._all_events_actors.add(actor)

    def remove_actor(self, actor: AbstractActor):
        if actor in self._actors:
            self._actors.remove(actor)
