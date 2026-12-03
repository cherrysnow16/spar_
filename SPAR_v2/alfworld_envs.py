"""ALFWorld (TextWorld) vector env; each worker also tracks location, held object, object states
(heated/cooled/cleaned) and where the agent moved objects, returned in infos for SPAR's node text."""
import os
import re

import ray
import yaml

from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment


class AlfworldWorker:

    def __init__(self, config, seed, base_env):
        self.env = base_env.init_env(batch_size=1)
        self.env.seed(seed)
        self.history_items = {}
        self.location = "middle of a room"
        self.holding = "nothing"
        self.item_location = {}
        self.history_list = []
        self.done = False

    def _update_item_location(self, old_holding):
        obj = old_holding
        if obj == 'nothing':
            obj = self.holding
        assert obj != 'nothing', \
            f"old_holding {old_holding}, self.holding {self.holding}, obj {obj}, self.location {self.location}, self.history_list\n {self.history_list}"

        if obj not in self.item_location:
            assert self.holding == obj
            self.item_location[obj] = {'old_location': self.location, 'new_location': self.location}
        else:
            if old_holding == obj:
                self.item_location[obj]['new_location'] = self.location
            elif self.holding == obj:
                self.item_location[obj]['new_location'] = self.item_location[obj]['old_location']

    def _update_item_state(self, action, obs):
        action = action.lower().strip()

        match = re.match(r"^(heat|cool|clean|slice)\s+([\w\s\d]+?)(?:\s+with\s+[\w\s\d]+)?$", action)
        if not match:
            return

        verb, obj = match.groups()
        obj = obj.strip()

        if verb not in obs:
            return
        if obj not in self.history_items:
            self.history_items[obj] = {
                "heated": False,
                "cooled": False,
                "cleaned": False,
                "slice": False
            }

        if verb == "heat":
            self.history_items[obj]["heated"] = True
        elif verb == "cool":
            self.history_items[obj]["cooled"] = True
        elif verb == "clean":
            self.history_items[obj]["cleaned"] = True
        elif verb == "slice":
            self.history_items[obj]["sliced"] = True

    def _update_position(self, action, obs):
        action = action.lower().strip()

        match = re.match(r"^go to\s+(.+)$", action)
        if not match:
            return

        target_location = match.group(1).strip()
        assert target_location in obs, \
            f"target_location {target_location} not in obs {obs}; action {action}, self.location {self.location}, self.history_list\n {self.history_list}"

        self.location = target_location

    def _update_held_items(self, action, obs):
        action = action.lower().strip()

        old_holding = self.holding

        match_take = re.match(r"^take\s+(.+?)(?:\s+from\s+.+)?$", action)
        if match_take:
            obj = match_take.group(1).strip()
            assert self.holding == 'nothing', \
                f"action {action}, obs {obs}, self.holding {self.holding}, self.location {self.location}, self.history_list\n {self.history_list}"
            if obj in obs:
                self.holding = obj

        match_drop = re.match(r"^drop\s+(.+)$", action)
        if match_drop:
            obj = match_drop.group(1).strip()
            if obj in obs:
                self.holding = "nothing"

        match_put = re.match(r"^(put|place)\s+(.+?)\s+(?:in|on)\s+.+$", action)
        if match_put:
            obj = match_put.group(2).strip()
            if obj in obs:
                self.holding = "nothing"

        match_move = re.match(r"^move\s+(.+?)(?:\s+to\s+.+)?$", action)
        if match_move:
            obj = match_move.group(1).strip()
            assert self.holding == obj, \
                f"action {action}, obs {obs}, self.holding {self.holding}, self.location {self.location}, self.history_list\n {self.history_list}"
            if obj in obs:
                self.holding = "nothing"

        if old_holding != self.holding:
            self._update_item_location(old_holding)

    def step(self, action):
        obs, scores, dones, infos = self.env.step([action])
        self.history_list.append((f"action:{action}", f"obs:{obs}", f"self.location: {self.location}",
                                  f"self.holding: {self.holding}", f"self.history_items: {self.history_items}",
                                  f"self.item_location: {self.item_location}"))
        if ("Nothing happens" not in obs[0]) and (not self.done):
            self._update_item_state(action, obs[0])
            self._update_position(action, obs[0])
            self._update_held_items(action, obs[0])
        self.done = dones[0]
        infos['observation_text'] = obs
        infos['obs_location'] = [self.location]
        infos['obs_holding'] = [self.holding]
        infos['items_info'] = [self.history_items]
        infos['item_location'] = [self.item_location]
        return obs, scores, dones, infos

    def reset(self):
        obs, infos = self.env.reset()
        self.history_items = {}
        self.location = "middle of a room"
        self.holding = "nothing"
        self.item_location = {}
        self.history_list = []
        self.done = False
        infos['obs_location'] = [self.location]
        infos['obs_holding'] = [self.holding]
        infos['items_info'] = [self.history_items]
        infos['item_location'] = [self.item_location]
        infos['observation_text'] = obs
        return obs, infos


class AlfworldEnvs:
    def __init__(self, alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
        if not ray.is_initialized():
            ray.init()

        assert os.path.exists(alf_config_path), "Invalid config file"
        with open(alf_config_path) as reader:
            config = yaml.safe_load(reader)
        eval_dataset = env_kwargs.get('eval_dataset', 'eval_in_distribution')
        base_env = get_environment(config['env']['type'])(config, train_eval='train' if is_train else eval_dataset)
        self.num_processes = env_num * group_n
        self.group_n = group_n

        env_worker = ray.remote(**resources_per_worker)(AlfworldWorker)
        self.workers = [env_worker.remote(config, seed + (i // self.group_n), base_env)
                        for i in range(self.num_processes)]
        self.prev_admissible_commands = [None for _ in range(self.num_processes)]

    def step(self, actions):
        assert len(actions) == self.num_processes, \
            "The num of actions must be equal to the num of processes"

        results = ray.get([worker.step.remote(actions[i]) for i, worker in enumerate(self.workers)])
        text_obs_list, rewards_list, dones_list, info_list = [], [], [], []
        for i, (obs, scores, dones, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0]
            text_obs_list.append(obs[0])
            dones_list.append(dones[0])
            info_list.append(info)
            self.prev_admissible_commands[i] = info['admissible_commands']
            rewards_list.append(10.0 * float(info['won']))
        return text_obs_list, None, rewards_list, dones_list, info_list

    def reset(self):
        results = ray.get([worker.reset.remote() for worker in self.workers])
        text_obs_list, info_list = [], []
        for i, (obs, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0]
            text_obs_list.append(obs[0])
            self.prev_admissible_commands[i] = info['admissible_commands']
            info_list.append(info)
        return text_obs_list, None, info_list

    @property
    def get_admissible_commands(self):
        return self.prev_admissible_commands

    def close(self):
        for worker in self.workers:
            ray.kill(worker)
