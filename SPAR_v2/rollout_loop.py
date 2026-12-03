"""Multi-turn rollout (text envs); training batches get SPAR subgoal beliefs before they are collated."""
import uuid
from typing import Dict, List

import numpy as np
import torch
from transformers import PreTrainedTokenizer

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask

from SPAR_v2.core_spar import annotate_spar_beliefs, to_hashable


def to_list_of_dict(batch: DataProto) -> list[dict]:
    keys = list(batch.batch.keys())
    return [{**{k: batch.batch[k][i] for k in keys}, **{k: v[i] for k, v in batch.non_tensor_batch.items()}}
            for i in range(len(batch.batch['input_ids']))]


def torch_to_numpy(tensor, is_object=False):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().numpy()
    elif not isinstance(tensor, np.ndarray):
        raise ValueError(f"Unsupported type: {type(tensor)})")
    return tensor.astype(object) if is_object else tensor


class TrajectoryCollector:
    def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor

    def preprocess_single_sample(self, item: int, gen_batch: DataProto, obs: Dict):
        chat = np.array([{"content": obs['text'][item], "role": "user"}])
        prompt = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        # Qwen3.5 templates pre-fill an empty think block; drop it so the policy writes <think>...</think><action>...</action> itself
        empty_think = "<think>\n\n</think>\n\n"
        if prompt.endswith(empty_think):
            prompt = prompt[:-len(empty_think)]

        max_len, truncation = self.config.data.max_prompt_length, self.config.data.truncation
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt, tokenizer=self.tokenizer, max_length=max_len,
            pad_token_id=self.tokenizer.pad_token_id, left_pad=True, truncation=truncation)
        raw_prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > max_len:
            if truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-max_len:]
            elif truncation == "right":
                raw_prompt_ids = raw_prompt_ids[:max_len]
            elif truncation == "middle":
                raw_prompt_ids = raw_prompt_ids[:max_len // 2] + raw_prompt_ids[-(max_len - max_len // 2):]
            elif truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {max_len}.")

        row_dict = {
            'input_ids': input_ids[0],
            'attention_mask': attention_mask[0],
            'position_ids': compute_position_id_with_mask(attention_mask)[0],
            'raw_prompt_ids': raw_prompt_ids,
            'anchor_obs': obs['anchor'][item],
            'index': item,
            'data_source': gen_batch.non_tensor_batch['data_source'][item],
        }
        if obs.get('graph') is not None:
            row_dict['graph_obs'] = obs['graph'][item]
        if self.config.data.get('return_raw_chat', False):
            row_dict['raw_prompt'] = chat.tolist()
        return row_dict

    def preprocess_batch(self, gen_batch: DataProto, obs: Dict) -> DataProto:
        rows = [self.preprocess_single_sample(item, gen_batch, obs) for item in range(len(gen_batch.batch['input_ids']))]
        return DataProto.from_single_dict(data=collate_fn(rows), meta_info=gen_batch.meta_info)

    def gather_rollout_data(self, total_batch_list: List[List[Dict]], episode_rewards: np.ndarray,
                            episode_lengths: np.ndarray, success: Dict[str, np.ndarray], traj_uid: np.ndarray,
                            tool_callings: np.ndarray) -> DataProto:
        """Active steps only; the last step of a successful episode gets next_obs/next_graph_obs = 'success'."""
        batch_size = len(total_batch_list)
        success_rate = {key: np.mean(value) for key, value in success.items()}
        episode_success = success.get("success_rate")
        if episode_success is None or len(episode_success) != batch_size:
            raise ValueError("missing per-episode success values")
        effective_batch = []
        for bs in range(batch_size):
            for t, data in enumerate(total_batch_list[bs]):
                assert traj_uid[bs] == data['traj_uid'], "data is not from the same trajectory"
                if data['active_masks']:
                    data['episode_rewards'] = episode_rewards[bs]
                    data['episode_lengths'] = episode_lengths[bs]
                    data['tool_callings'] = tool_callings[bs]
                    data.update(success_rate)
                    data["episode_success"] = float(episode_success[bs])
                    data['anchor_obs'] = to_hashable(data['anchor_obs'])
                    data['next_obs'] = to_hashable(data['next_obs'])
                    if episode_rewards[bs] > 0 and t == len(total_batch_list[bs]) - 1:
                        data['next_obs'] = 'success'
                        if 'next_graph_obs' in data:
                            data['next_graph_obs'] = 'success'
                    effective_batch.append(data)
                elif episode_rewards[bs] > 0 and total_batch_list[bs][t - 1]['active_masks']:
                    effective_batch[-1]['next_obs'] = 'success'
                    if 'next_graph_obs' in effective_batch[-1]:
                        effective_batch[-1]['next_graph_obs'] = 'success'
        return DataProto.from_single_dict(data=collate_fn(effective_batch))

    def vanilla_multi_turn_loop(self, gen_batch: DataProto, actor_rollout_wg, envs):
        batch_size = len(gen_batch.batch)
        obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))
        assert batch_size == len(obs['text']), f"gen_batch size {batch_size} does not match obs size {len(obs['text'])}"

        # uid: one per group of env.rollout.n envs (the same task); traj_uid: one per env
        if self.config.env.rollout.n > 0:
            uid_batch = []
            for i in range(batch_size):
                if i % self.config.env.rollout.n == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else:
            uid = str(uuid.uuid4())
            uid_batch = np.array([uid for _ in range(batch_size)], dtype=object)
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object)
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.float32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        tool_callings = np.zeros(batch_size, dtype=np.float32)
        for _step in range(self.config.env.max_steps):
            active_masks = np.logical_not(is_done)

            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)
            non_tensor_keys = ["raw_prompt_ids"] + (["raw_prompt"] if "raw_prompt" in batch.non_tensor_batch else [])
            batch_input = batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"],
                                    non_tensor_batch_keys=non_tensor_keys)
            batch_input.meta_info = gen_batch.meta_info

            batch_input_padded, pad_size = pad_dataproto_to_divisor(batch_input, actor_rollout_wg.world_size)
            batch_output = unpad_dataproto(actor_rollout_wg.generate_sequences(batch_input_padded), pad_size=pad_size)

            batch.non_tensor_batch['uid'] = uid_batch
            batch.non_tensor_batch['traj_uid'] = traj_uid
            batch = batch.union(batch_output)

            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)

            # ALFWorld: an extra 'inventory' env step per policy step, used by SPAR's state_preprocess
            if hasattr(envs, "get_inventory"):
                batch.non_tensor_batch["inventory_state"] = envs.get_inventory(batch_size)

            next_obs, rewards, dones, infos = envs.step(text_actions)
            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                dones = dones.squeeze(1)

            if 'is_action_valid' in infos[0]:
                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)
            else:
                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)

            if 'tool_calling' in infos[0]:
                tool_callings[active_masks] += np.array([info['tool_calling'] for info in infos], dtype=np.float32)[active_masks]
            episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]
            episode_lengths[active_masks] += 1

            assert len(rewards) == batch_size, f"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments"
            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)
            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)
            batch.non_tensor_batch['text_actions'] = np.array(text_actions, dtype=object)
            batch.non_tensor_batch['next_obs'] = next_obs['anchor']
            if next_obs.get('graph') is not None:
                batch.non_tensor_batch['next_graph_obs'] = np.array(next_obs['graph'], dtype=object)
            batch.non_tensor_batch["infos"] = np.asarray(infos, dtype=object)

            for i, step in enumerate(to_list_of_dict(batch)):
                total_batch_list[i].append(step)
                total_infos[i].append(infos[i])

            is_done = np.logical_or(is_done, dones)
            obs = next_obs
            if is_done.all():
                break

        success: Dict[str, np.ndarray] = envs.success_evaluator(
            total_infos=total_infos, total_batch_list=total_batch_list,
            episode_rewards=episode_rewards, episode_lengths=episode_lengths)
        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings

    def multi_turn_loop(self, gen_batch: DataProto, actor_rollout_wg, envs, is_train: bool = True) -> DataProto:
        if is_train:
            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)

        total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = \
            self.vanilla_multi_turn_loop(gen_batch=gen_batch, actor_rollout_wg=actor_rollout_wg, envs=envs)

        if is_train:
            total_batch_list = annotate_spar_beliefs(total_batch_list, self.config, self.tokenizer, envs,
                                                     actor_rollout_wg)

        return self.gather_rollout_data(total_batch_list=total_batch_list, episode_rewards=episode_rewards,
                                        episode_lengths=episode_lengths, success=success, traj_uid=traj_uid,
                                        tool_callings=tool_callings)
