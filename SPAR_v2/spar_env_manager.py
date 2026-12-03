"""Environment managers: GiGPO's ALFWorld / WebShop managers and the GraphGPO SciWorld manager (identical policy prompts and success metrics)
plus what SPAR needs: graph node text ('graph'), and state/action lists for subgoal annotation
(state_preprocess + clean_trajectory)."""
import os
import re
from functools import partial
from typing import List

from omegaconf import OmegaConf

from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.environments.env_manager import AlfWorldEnvironmentManager as _GiGPOAlfWorldEnvironmentManager
from agent_system.environments.env_manager import WebshopEnvironmentManager as _GiGPOWebshopEnvironmentManager
from agent_system.environments.prompts import SCIWORLD_TEMPLATE, SCIWORLD_TEMPLATE_NO_HIS
from agent_system.memory import SimpleMemory


class AlfWorldEnvironmentManager(_GiGPOAlfWorldEnvironmentManager):
    """Policy prompt = GiGPO's (raw obs). Node text adds location/holding/moving history:
    'graph'  = raw obs + location/holding + moving history (GraphGPO graph nodes)
    'anchor' = graph text + sorted admissible actions (step groups of the advantage)"""

    def reset(self, kwargs):
        observations, infos = super().reset(kwargs)
        self._add_node_text(observations, infos)
        return observations, infos

    def step(self, text_actions: List[str]):
        next_observations, rewards, dones, infos = super().step(text_actions)
        self._add_node_text(next_observations, infos)
        return next_observations, rewards, dones, infos

    def _add_node_text(self, observations, infos):
        location_holding, item_location = self.get_location_holding(infos)
        graph = [f"{o} {lh} {il}" for o, lh, il in zip(observations['anchor'], location_holding, item_location)]
        observations['graph'] = graph
        observations['anchor'] = [f"{g} {','.join(sorted(commands))}"
                                  for g, commands in zip(graph, self.envs.get_admissible_commands)]

    def get_inventory(self, batch_size: int) -> List[str]:
        # extra env step per policy step (counts toward the env's 50-step episode limit)
        text_obs, _, _, _, _ = self.envs.step(["inventory"] * batch_size)
        return text_obs

    def get_location_holding(self, infos):
        text_location_holding = []
        text_item_location = []
        for info in infos:
            items_info = info['items_info']
            obs_location = info['obs_location']
            obs_holding = info['obs_holding']
            item_location = info['item_location']
            holding_state_holding = ''
            for k, v in items_info.items():
                if k in obs_holding:
                    for s, ok in v.items():
                        if ok:
                            holding_state_holding += f"{s} "
            if holding_state_holding != '':
                holding_state_holding = f"({holding_state_holding.strip()})"
            elif obs_holding != 'nothing':
                holding_state_holding = "(unprocessed)"

            obs_item_location = ''
            for obj, location in item_location.items():
                holding_state = ""
                if obj in items_info:
                    for s, ok in items_info[obj].items():
                        if ok:
                            holding_state += f"{s} "
                holding_state = f"({holding_state.strip()})" if holding_state != "" else "(unprocessed)"

                if (location['old_location'] != location['new_location']) or \
                        ((holding_state != "(unprocessed)") and (obs_holding != obj)):
                    obs_item_location += (f"{obj}{holding_state} from {location['old_location']} "
                                          f"move to {location['new_location']};")

            if obs_item_location != "":
                obs_item_location = f"History moving list by you: {obs_item_location}"
            text_item_location.append(obs_item_location)
            text_location_holding.append(
                f"Location: {obs_location}. Items in hand (status): {obs_holding}{holding_state_holding}.")
        return text_location_holding, text_item_location

    _PATTERNS = {
        'cool': re.compile(r"You cool the (.*?) using"),
        'heat': re.compile(r"You heat the (.*?) using"),
        'clean': re.compile(r"You clean the (.*?) using"),
        'object': re.compile(r"((?:[a-zA-Z]+ ?)+ \d+)"),
        'a_prefix': re.compile(r"\ba ([a-zA-Z]+ ?\d+)"),
    }

    def state_preprocess(self, total_batch_list, tokenizer):
        """-> per trajectory: states [{state, reward, active_masks}] (state = anchor + inventory with
        heated/cooled/cleaned marks) and projected actions. Rewrites anchor_obs of total_batch_list."""
        patterns = self._PATTERNS
        success_state = "You Won!"

        positions, responses = [], []
        for i, traj in enumerate(total_batch_list):
            for j in range(1, len(traj)):
                positions.append((i, j - 1))
                responses.append(traj[j - 1]['responses'])
                if not traj[j]['active_masks']:
                    break
        actions = self.projection_f(tokenizer.batch_decode(responses), self.envs.get_admissible_commands)[0] \
            if responses else []
        action_map = {pos: str(a) for pos, a in zip(positions, actions)}

        raw_state_list, raw_action_list = [], []
        for i, traj in enumerate(total_batch_list):
            object_state_dict = {"cool": set(), "heat": set(), "clean": set()}
            initial_state = f"{traj[0]['anchor_obs']} {traj[0]['inventory_state']}"
            state_seq = [{"state": initial_state, "reward": 0, "active_masks": traj[0]['active_masks']}]
            total_batch_list[i][0]['anchor_obs'] = initial_state
            action_seq = []

            for j in range(1, len(traj)):
                if not traj[j]['active_masks']:
                    state_seq.append({"state": success_state, "reward": traj[j - 1]['rewards'],
                                      "active_masks": traj[j - 1]['active_masks']})
                    total_batch_list[i][j]['anchor_obs'] = success_state
                    action_seq.append(action_map.get((i, j - 1), ""))
                    break

                anchor_obs = traj[j]['anchor_obs']
                for action in ('cool', 'heat', 'clean'):
                    match = patterns[action].search(anchor_obs)
                    if match:
                        obj = match.group(1)
                        if obj:
                            for other in object_state_dict:
                                if other != action:
                                    object_state_dict[other].discard(obj)
                            object_state_dict[action].add(obj)
                        break

                inventory_state = traj[j]['inventory_state']
                obj_state_map = {obj: key for key, objs in object_state_dict.items() for obj in objs}
                if obj_state_map:
                    inventory_state_no_a = patterns['a_prefix'].sub(r"\1", inventory_state)
                    replace_map = {obj: f"{obj} ({obj_state_map[obj]}ed)"
                                   for obj in patterns['object'].findall(inventory_state_no_a) if obj in obj_state_map}
                    if replace_map:
                        inventory_state = patterns['object'].sub(
                            lambda m: replace_map.get(m.group(0), m.group(0)), inventory_state_no_a)

                traj[j]['inventory_state'] = inventory_state
                current_state = f"{traj[j]['anchor_obs']} {inventory_state}"
                state_seq.append({"state": current_state, "reward": traj[j - 1]['rewards'],
                                  "active_masks": traj[j - 1]['active_masks']})
                total_batch_list[i][j]['anchor_obs'] = current_state
                action_seq.append(action_map.get((i, j - 1), ""))

            raw_state_list.append(state_seq)
            raw_action_list.append(action_seq)
        return raw_state_list, raw_action_list

    def clean_trajectory(self, trajectory, idx_to_state):
        """Drop no-op steps (inventory/look/examine, "Nothing happens", self-loops); a dropped run is bridged
        from the state before it to the next real step."""
        def no_op(action, to_state, from_state):
            return (action in ["inventory", "look"] or "examine" in action
                    or "Nothing happens" in idx_to_state[to_state] or from_state == to_state)

        cleaned_trajectory = []
        for traj in trajectory:
            cleaned, j = [], 0
            while j < len(traj):
                from_state, action, to_state, from_reward, to_reward = traj[j]
                if no_op(action, to_state, from_state):
                    cur_from_state = from_state
                    while j < len(traj):
                        _, action, to_state, from_reward, to_reward = traj[j]
                        j += 1
                        if not no_op(action, to_state, cur_from_state):
                            cleaned.append((cur_from_state, action, to_state, from_reward, to_reward))
                            break
                else:
                    cleaned.append(traj[j])
                    j += 1
            cleaned_trajectory.append(cleaned)
        return cleaned_trajectory


def _webshop_admissible(action: str, obs: str) -> bool:
    """search[...] on the search page, or click[x] where x is a clickable of the page obs:
    a [button] ... [button_] text (text_rich) or a [SEP] segment (text)."""
    m = re.fullmatch(r"(search|click)\[(.+)\]", action.strip())
    if not m:
        return False
    if "[button]" in obs or "[clicked button]" in obs:
        clickables = {b.strip().lower() for b in re.findall(r"\[(?:clicked )?button\] (.+?) \[(?:clicked )?button_\]", obs)}
    else:
        clickables = {s.strip().strip("'").lower() for s in obs.split(" [SEP] ")}
    return "search" in clickables if m.group(1) == "search" else m.group(2).strip() in clickables


class WebshopEnvironmentManager(_GiGPOWebshopEnvironmentManager):
    """Graph node text = anchor (the page obs)."""

    END_STATE = "Episode finished."

    def extract_task(self, text_obs: List[str]):
        # text obs: "WebShop [SEP] Instruction: [SEP] <task> ..."; text_rich: "WebShop\nInstruction: \n<task>\n..."
        # (same as recipe/GraphGPO; format_obs then keeps a text_rich obs as is, as in GraphGPO)
        tasks = []
        for obs in text_obs:
            parts = obs.split(" [SEP] ") if '[SEP]' in obs else obs.split("\n")
            assert parts[1].strip() == 'Instruction:'
            tasks.append(parts[2])
        return tasks

    def reset(self, kwargs):
        observations, infos = super().reset(kwargs)
        observations['graph'] = list(observations['anchor'])
        return observations, infos

    def step(self, text_actions: List[str]):
        next_observations, rewards, dones, infos = super().step(text_actions)
        next_observations['graph'] = list(next_observations['anchor'])
        return next_observations, rewards, dones, infos

    def state_preprocess(self, total_batch_list, tokenizer):
        """-> per trajectory: states [{state, reward, active_masks}] (len = steps + 1) and projected actions."""
        positions, responses = [], []
        for i, traj in enumerate(total_batch_list):
            for j in range(1, len(traj)):
                positions.append((i, j - 1))
                responses.append(traj[j - 1]['responses'])
                if not traj[j]['active_masks']:
                    break
        actions = self.projection_f(tokenizer.batch_decode(responses))[0] if responses else []
        action_map = dict(zip(positions, actions))

        raw_state_list, raw_action_list = [], []
        for i, traj in enumerate(total_batch_list):
            state_seq = [{"state": traj[0]['anchor_obs'], "reward": 0, "active_masks": traj[0]['active_masks']}]
            action_seq = []
            for j in range(1, len(traj)):
                ended = not traj[j]['active_masks']
                state_seq.append({"state": self.END_STATE if ended else traj[j]['anchor_obs'],
                                  "reward": traj[j - 1]['rewards'],
                                  "active_masks": traj[j - 1]['active_masks']})
                action_seq.append(str(action_map[(i, j - 1)]))
                if ended:
                    break
            raw_state_list.append(state_seq)
            raw_action_list.append(action_seq)
        return raw_state_list, raw_action_list

    def clean_trajectory(self, trajectory, idx_to_state):
        """Drop inadmissible actions (the page does not change). Admissible no-op clicks are kept:
        selecting a product option leaves the text obs unchanged."""
        return [[step for step in traj if _webshop_admissible(step[1], idx_to_state[step[0]])]
                for traj in trajectory]


class SciWorldEnvironmentManager(EnvironmentManagerBase):
    """SciWorld manager of the GraphGPO SciWorld baseline (GiGPO-style prompt with history and valid actions);
    graph node text = anchor = raw obs."""

    # observation / waiting actions and no-op feedback dropped from the actions shown to the subgoal LLM
    NO_OP_ACTIONS = ("look around", "look at ", "look in ", "inventory", "wait", "task")
    # failed / no-op feedback observed in ScienceWorld 1.2 ("The door is not moveable.", "Unknown action. ...", ...)
    NO_OP_FEEDBACK = ("No known action matches that input", "Unknown action", "not clear how to", "I'm not sure how to",
                      " is not ", "You can't ", " is already ", "does not appear to produce", "no items to mix",
                      "There is only one thing", "Ambiguous request")

    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs):
        text_obs, infos = self.envs.reset()
        self.tasks = [info['task_description'] for info in infos]
        self.pre_text_obs = text_obs
        self.memory.reset(batch_size=len(text_obs))
        observations = {'text': self.build_text_obs(text_obs, infos, init=True), 'image': None,
                        'anchor': text_obs.copy(), 'graph': text_obs.copy()}
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        text_obs, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = text_obs
        next_observations = {'text': self.build_text_obs(text_obs, infos), 'image': None,
                             'anchor': text_obs.copy(), 'graph': text_obs.copy()}
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])
        return next_observations, to_numpy(rewards), to_numpy(dones), infos

    def build_text_obs(self, text_obs: List[str], infos: List[dict], init: bool = False) -> List[str]:
        postprocess_text_obs = []
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                self.config.env.history_length, obs_key="text_obs", action_key="action")
        for i in range(len(text_obs)):
            available_actions = infos[i].get('available_actions', '')
            if init or self.config.env.history_length <= 0:
                obs = SCIWORLD_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i],
                    available_actions=available_actions,
                )
            else:
                obs = SCIWORLD_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    available_actions=available_actions,
                )
            postprocess_text_obs.append(obs)
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            if total_batch_list[batch_idx][i]['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                raw_score = float(info.get('task_score', 0))
                success['success_rate'].append(won_value)
                success['task_score'].append(raw_score)
                success['task_score_no_penalty'].append(max(0.0, raw_score))
                task_num = info.get('task_num')
                if task_num is not None:
                    success[f'task_{task_num}_success_rate'].append(won_value)
                return

    def state_preprocess(self, total_batch_list, tokenizer):
        """-> per trajectory: states [{state, reward, active_masks}] (raw obs, len = steps + 1) and projected actions."""
        positions, responses = [], []
        for i, traj in enumerate(total_batch_list):
            for j in range(1, len(traj)):
                positions.append((i, j - 1))
                responses.append(traj[j - 1]['responses'])
                if not traj[j]['active_masks']:
                    break
        actions = self.projection_f(tokenizer.batch_decode(responses))[0] if responses else []
        action_map = dict(zip(positions, actions))

        raw_state_list, raw_action_list = [], []
        for i, traj in enumerate(total_batch_list):
            state_seq = [{"state": traj[0]['anchor_obs'], "reward": 0, "active_masks": traj[0]['active_masks']}]
            action_seq = []
            for j in range(1, len(traj)):
                state_seq.append({"state": traj[j]['anchor_obs'], "reward": traj[j - 1]['rewards'],
                                  "active_masks": traj[j - 1]['active_masks']})
                action_seq.append(str(action_map[(i, j - 1)]))
                if not traj[j]['active_masks']:
                    break
            raw_state_list.append(state_seq)
            raw_action_list.append(action_seq)
        return raw_state_list, raw_action_list

    def clean_trajectory(self, trajectory, idx_to_state):
        """ALFWorld-style: drop observation/waiting actions, no-op feedback and self-loops; a dropped run is
        bridged from the state before it to the next real step."""
        def no_op(action, to_state, from_state):
            a = action.lower().strip()
            return (a.startswith(self.NO_OP_ACTIONS) or any(m in idx_to_state[to_state] for m in self.NO_OP_FEEDBACK)
                    or from_state == to_state)

        cleaned_trajectory = []
        for traj in trajectory:
            cleaned, j = [], 0
            while j < len(traj):
                from_state, action, to_state, from_reward, to_reward = traj[j]
                if no_op(action, to_state, from_state):
                    cur_from_state = from_state
                    while j < len(traj):
                        _, action, to_state, from_reward, to_reward = traj[j]
                        j += 1
                        if not no_op(action, to_state, cur_from_state):
                            cleaned.append((cur_from_state, action, to_state, from_reward, to_reward))
                            break
                else:
                    cleaned.append(traj[j])
                    j += 1
            cleaned_trajectory.append(cleaned)
        return cleaned_trajectory


def make_envs(config):
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    if "webshop" in config.env.env_name.lower():
        return _make_webshop_envs(config, group_n, resources_per_worker)
    if "sciworld" in config.env.env_name.lower():
        return _make_sciworld_envs(config, group_n, resources_per_worker)
    if config.env.env_name not in ('alfworld/AlfredThorEnv', 'alfworld/AlfredTWEnv'):
        raise ValueError(f"Unsupported environment: {config.env.env_name}")

    import agent_system.environments.env_package.alfworld as _alf_pkg
    from agent_system.environments.env_package.alfworld import alfworld_projection
    from SPAR_v2.alfworld_envs import AlfworldEnvs

    alf_config_path = os.path.join(os.path.dirname(os.path.abspath(_alf_pkg.__file__)), 'configs/config_tw.yaml')
    env_kwargs = {'eval_dataset': OmegaConf.select(config, 'env.alfworld.eval_dataset', default='eval_in_distribution')}
    _envs = AlfworldEnvs(alf_config_path, config.env.seed, config.data.train_batch_size, group_n,
                         resources_per_worker, is_train=True, env_kwargs=env_kwargs)
    _val_envs = AlfworldEnvs(alf_config_path, config.env.seed + 1000, config.data.val_batch_size, 1,
                             resources_per_worker, is_train=False, env_kwargs=env_kwargs)
    projection_f = partial(alfworld_projection)
    return (AlfWorldEnvironmentManager(_envs, projection_f, config),
            AlfWorldEnvironmentManager(_val_envs, projection_f, config))


def _make_webshop_envs(config, group_n, resources_per_worker):
    """Same env settings and task sampling as GiGPO (agent_system.environments.env_manager.make_envs)."""
    import time
    import agent_system.environments.env_package.webshop as _webshop_pkg
    from agent_system.environments.env_package.webshop import webshop_projection
    from SPAR_v2.webshop_envs import WebshopGroupedEnv

    data_dir = os.path.join(os.path.dirname(os.path.abspath(_webshop_pkg.__file__)), 'webshop/data')
    small = '_1000' if config.env.webshop.use_small else ''
    env_kwargs = {
        'observation_mode': OmegaConf.select(config, 'env.webshop.observation_mode', default='text'),
        'num_products': None,
        'human_goals': config.env.webshop.human_goals,
        'file_path': os.path.join(data_dir, f'items_shuffle{small}.json'),
        'attr_path': os.path.join(data_dir, f'items_ins_v2{small}.json'),
    }
    # several envs per Ray actor to stay under the container thread limit (SPAR_v2/webshop_envs.py)
    envs_per_actor = OmegaConf.select(config, 'env.webshop.envs_per_actor', default=8)
    _envs = WebshopGroupedEnv(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n,
                              is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker,
                              envs_per_actor=envs_per_actor)
    _val_envs = WebshopGroupedEnv(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1,
                                  is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker,
                                  envs_per_actor=envs_per_actor)
    projection_f = partial(webshop_projection)
    envs = WebshopEnvironmentManager(_envs, projection_f, config)
    val_envs = WebshopEnvironmentManager(_val_envs, projection_f, config)
    time.sleep((config.data.train_batch_size * group_n + config.data.val_batch_size) * 0.1)  # wait for the envs to be ready
    return envs, val_envs


def _make_sciworld_envs(config, group_n, resources_per_worker):
    """Same env settings and variation split as the GraphGPO SciWorld baseline."""
    import json
    import time
    import agent_system.environments.env_package.sciworld as _sci_pkg
    from agent_system.environments.env_package.sciworld import build_sciworld_envs, sciworld_projection

    variations_idx_path = OmegaConf.select(config, 'env.sciworld.variations_idx_path', default=None) or os.path.join(
        os.path.dirname(os.path.abspath(_sci_pkg.__file__)), 'variations_idx/L0_idx.json')
    with open(variations_idx_path, 'r') as f:
        variations_idx = json.load(f)
    env_kwargs = {
        'jar_path': None,
        'env_step_limit': config.env.max_steps,
        'simplifications_preset': OmegaConf.select(config, 'env.sciworld.simplifications_preset', default='easy'),
        'variations_idx': variations_idx,
    }
    # each env gets its own copy: SciWorldMultiProcessEnv replaces 'variations_idx' with its split
    _envs = build_sciworld_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n,
                                resources_per_worker=resources_per_worker, is_train=True, env_kwargs=dict(env_kwargs))
    _val_envs = build_sciworld_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1,
                                    resources_per_worker=resources_per_worker, is_train=False, env_kwargs=dict(env_kwargs))
    projection_f = partial(sciworld_projection)
    envs = SciWorldEnvironmentManager(_envs, projection_f, config)
    val_envs = SciWorldEnvironmentManager(_val_envs, projection_f, config)
    time.sleep((config.data.train_batch_size * group_n + config.data.val_batch_size) * 0.1)  # wait for the envs to be ready
    return envs, val_envs
