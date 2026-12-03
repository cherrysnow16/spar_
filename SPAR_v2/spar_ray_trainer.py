"""PPO trainer for SPAR v2 (FSDP actor/rollout hybrid engine + reference policy, no critic)."""
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Optional, Type

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_throughout_metrics, compute_timing_metrics
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.metric import reduce_metrics
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger

from SPAR_v2 import core_spar
from SPAR_v2.rollout_loop import TrajectoryCollector

WorkerType = Type[Worker]


class Role(Enum):
    ActorRollout = 2
    RefPolicy = 4


@dataclass
class ResourcePoolManager:
    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool
        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = self.get_n_gpus()
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    response_length = data.batch["responses"].size(1)
    response_mask = data.batch["attention_mask"][:, -response_length:]

    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)
    kld = kld * response_mask
    beta = kl_ctrl.value
    data.batch["token_level_rewards"] = data.batch["token_level_scores"] - beta * kld

    current_kl = torch.mean(masked_mean(kld, mask=response_mask, axis=-1), dim=0).item()
    kl_ctrl.update(current_kl=current_kl, n_steps=data.batch.batch_size[0])
    return data, {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}


def apply_invalid_action_penalty(data: DataProto, invalid_action_penalty_coef=float):
    """Subtract coef * invalid from the last response token's reward and from step_rewards."""
    reward_tensor = data.batch['token_level_scores']
    has_step_rewards = 'step_rewards' in data.batch.keys()
    for i in range(len(data)):
        data_item = data[i]
        prompt_ids = data_item.batch['prompts']
        valid_response_length = data_item.batch['attention_mask'][prompt_ids.shape[-1]:].sum()
        action_valids = data_item.non_tensor_batch['is_action_valid'].astype(np.float32)
        action_invalids = torch.tensor(1 - action_valids, dtype=torch.float32, device=prompt_ids.device).squeeze(0)
        reward_tensor[i, valid_response_length - 1] -= invalid_action_penalty_coef * action_invalids
        if has_step_rewards:
            data.batch['step_rewards'][i] -= invalid_action_penalty_coef * action_invalids

    valid_action_ratio = np.mean(data.non_tensor_batch['is_action_valid'].astype(np.float32)).item()
    return data, {'episode/valid_action_ratio': valid_action_ratio}


def compute_response_mask(data: DataProto):
    response_length = data.batch["responses"].size(1)
    return data.batch["attention_mask"][:, -response_length:]


def compute_advantage(data: DataProto, step_advantage_w=1.0, episode_advantage_w=1.0, advantage_mode="mean_std_norm"):
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    advantages, returns = core_spar.compute_spar_outcome_advantage(
        token_level_rewards=data.batch['token_level_rewards'],
        step_rewards=data.batch['step_rewards'],
        response_mask=data.batch['response_mask'],
        anchor_obs=data.non_tensor_batch['anchor_obs'],
        index=data.non_tensor_batch['uid'],
        traj_index=data.non_tensor_batch['traj_uid'],
        step_advantage_w=step_advantage_w,
        episode_advantage_w=episode_advantage_w,
        mode=advantage_mode,
    )
    data.batch['advantages'] = advantages
    data.batch['returns'] = returns
    return data


def adjust_batch(config, data: DataProto) -> DataProto:
    """Duplicate random rows so the batch divides every micro batch size x world size."""
    world_size = config.trainer.n_gpus_per_node * config.trainer.nnodes
    size_divisor = np.lcm.reduce(np.array([
        config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu * world_size,
        config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu * world_size,
        config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu * world_size,
    ])).item()
    remainder = len(data) % size_divisor
    if remainder == 0:
        return data
    dup_indices = np.random.choice(len(data), size_divisor - remainder, replace=False)
    return DataProto.concat([data, data.select_idxs(dup_indices)])


def build_validation_episode_records(prompts, outputs, scores, traj_uids, episode_successes, data_sources, tool_callings):
    """Per-episode validation records (trainer.validation_data_dir)."""
    fields = {"prompts": prompts, "outputs": outputs, "scores": scores, "traj_uids": traj_uids,
              "episode_successes": episode_successes, "data_sources": data_sources, "tool_callings": tool_callings}
    lengths = {name: len(values) for name, values in fields.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"validation row lengths differ: {lengths}")

    records_by_uid = {}
    for row_index, uid_value in enumerate(traj_uids):
        uid = str(uid_value)
        success = float(episode_successes[row_index])
        if success not in (0.0, 1.0):
            raise ValueError(f"non-binary episode success for {uid}: {success}")
        if uid not in records_by_uid:
            prompt = str(prompts[row_index])
            records_by_uid[uid] = {
                "episode_index": len(records_by_uid),
                "policy_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "policy_prompt": prompt,
                "actions": [],
                "steps": [],
                "success": int(success),
                "score": 0.0,
                "data_source": str(data_sources[row_index]),
                "tool_call_count": float(tool_callings[row_index]),
            }
        record = records_by_uid[uid]
        if record["success"] != int(success):
            raise ValueError(f"inconsistent episode success for {uid}")
        record["actions"].append(str(outputs[row_index]))
        record["steps"].append({"step": len(record["steps"]), "prompt": str(prompts[row_index]),
                                "response": str(outputs[row_index]), "score": float(scores[row_index])})
        record["score"] += float(scores[row_index])
    return list(records_by_uid.values())


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timing_raw.get(name, 0) + timer.last


_GEN_KEYS = ["input_ids", "attention_mask", "position_ids"]


def _pop_gen_batch(batch: DataProto) -> DataProto:
    non_tensor_keys = ["raw_prompt_ids", "data_source"] + [
        k for k in ("raw_prompt", "env_kwargs") if k in batch.non_tensor_batch]
    return batch.pop(batch_keys=_GEN_KEYS, non_tensor_batch_keys=non_tensor_keys)


class RayPPOTrainer:

    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
        traj_collector: TrajectoryCollector = None,
        envs=None,
        val_envs=None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.envs = envs
        self.val_envs = val_envs
        self.traj_collector = traj_collector

        assert config.actor_rollout_ref.hybrid_engine, "Currently, only support hybrid engine"
        assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"
        assert config.algorithm.adv_estimator == "spar", f"adv_estimator must be spar, got {config.algorithm.adv_estimator}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()
        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0

        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str, param: str):
            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param}_per_gpu'.")
            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param}_per_gpu'. Please remove '{name}.{param}' because only '*_{param}_per_gpu'" + "is supported (the former is deprecated).")

        actor, ref, rollout = config.actor_rollout_ref.actor, config.actor_rollout_ref.ref, config.actor_rollout_ref.rollout
        if not actor.use_dynamic_bsz:
            check_mutually_exclusive(actor.ppo_micro_batch_size, actor.ppo_micro_batch_size_per_gpu, "actor_rollout_ref.actor", "micro_batch_size")
            if self.use_reference_policy:
                check_mutually_exclusive(ref.log_prob_micro_batch_size, ref.log_prob_micro_batch_size_per_gpu, "actor_rollout_ref.ref", "log_prob_micro_batch_size")
            check_mutually_exclusive(rollout.log_prob_micro_batch_size, rollout.log_prob_micro_batch_size_per_gpu, "actor_rollout_ref.rollout", "log_prob_micro_batch_size")
            if actor.ppo_micro_batch_size is not None:
                assert actor.ppo_mini_batch_size % actor.ppo_micro_batch_size == 0
                assert actor.ppo_micro_batch_size * actor.get("ulysses_sequence_parallel_size", 1) >= n_gpus

        assert actor.loss_agg_mode in ["token-mean", "seq-mean-token-sum", "seq-mean-token-mean", "seq-mean-token-sum-norm"], f"Invalid loss_agg_mode: {actor.loss_agg_mode}"
        if config.algorithm.use_kl_in_reward and actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")
        if actor.strategy == "fsdp" and (actor.get("ulysses_sequence_parallel_size", 1) > 1 or ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
        if rollout.val_kwargs.do_sample:
            assert rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"
        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        self.train_dataset, self.val_dataset = train_dataset, val_dataset
        num_workers = self.config.data.get("dataloader_num_workers", 8)
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )
        val_batch_size = self.config.data.val_batch_size
        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size if val_batch_size is not None else len(self.val_dataset),
            num_workers=num_workers,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )
        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"
        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps
        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        generations_to_log = self.config.trainer.log_val_generations
        if generations_to_log == 0:
            return
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])
        np.random.RandomState(42).shuffle(samples)
        self.validation_generations_logger.log(self.config.trainer.logger, samples[:generations_to_log], self.global_steps)

    def _validate(self):
        reward_tensor_lst, data_source_lst, tool_calling_list, traj_uid_list, episode_success_list = [], [], [], [], []
        success_rate_dict = {}
        sample_inputs, sample_outputs, sample_scores, sample_step_prompts = [], [], [], []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)
            sample_inputs.extend(self.tokenizer.decode(ids, skip_special_tokens=True) for ids in test_batch.batch["input_ids"])

            test_gen_batch = _pop_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            test_batch = self.traj_collector.multi_turn_loop(gen_batch=test_gen_batch, actor_rollout_wg=self.actor_rollout_wg,
                                                             envs=self.val_envs, is_train=False)
            print('validation generation end')
            sample_outputs.extend(self.tokenizer.decode(ids, skip_special_tokens=True) for ids in test_batch.batch["responses"])
            sample_step_prompts.extend(self.tokenizer.decode(ids, skip_special_tokens=True) for ids in test_batch.batch["prompts"])

            reward_tensor = self.val_reward_fn(test_batch, return_dict=True)["reward_tensor"]
            sample_scores.extend(reward_tensor.sum(-1).cpu().tolist())
            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))
            tool_calling_list.append(test_batch.non_tensor_batch['tool_callings'])
            traj_uid_list.append(test_batch.non_tensor_batch['traj_uid'])
            episode_success_list.append(test_batch.non_tensor_batch["episode_success"])
            for k, v in test_batch.non_tensor_batch.items():
                if 'success_rate' in k:
                    assert all(x == v[0] for x in v[1:]), f'not all {k} are the same'
                    success_rate_dict.setdefault(k, []).append(v[0])

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()
        data_sources = np.concatenate(data_source_lst, axis=0)
        tool_callings = np.concatenate(tool_calling_list, axis=0)
        traj_uids = np.concatenate(traj_uid_list, axis=0)

        validation_data_dir = self.config.trainer.get("validation_data_dir", None)
        if validation_data_dir:
            records = build_validation_episode_records(
                prompts=sample_step_prompts, outputs=sample_outputs, scores=reward_tensor.tolist(), traj_uids=traj_uids,
                episode_successes=np.concatenate(episode_success_list, axis=0), data_sources=data_sources,
                tool_callings=tool_callings)
            os.makedirs(validation_data_dir, exist_ok=True)
            validation_path = os.path.join(validation_data_dir, f"{self.global_steps}.jsonl")
            with open(validation_path, "w") as validation_file:
                for record in records:
                    validation_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"Dumped {len(records)} validation episodes to {validation_path}")

        metric_dict = {}
        rewards = reward_tensor.tolist()
        for data_source in dict.fromkeys(data_sources):
            metric_dict[f'val/{data_source}/test_score'] = np.mean(
                [r for r, ds in zip(rewards, data_sources) if ds == data_source])
        _, unique_idx = np.unique(traj_uids, return_index=True)
        unique_sources, unique_tool_calls = data_sources[unique_idx], tool_callings[unique_idx].tolist()
        for data_source in dict.fromkeys(unique_sources):
            metric_dict[f'val/{data_source}/tool_call_count/mean'] = np.mean(
                [c for c, ds in zip(unique_tool_calls, unique_sources) if ds == data_source])
        for k, v in success_rate_dict.items():
            metric_dict[f'val/{k}'] = np.mean(v)
        return metric_dict

    def init_workers(self):
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
        self.resource_pool_to_cls[resource_pool]["actor_rollout"] = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.ActorRollout], config=self.config.actor_rollout_ref, role="actor_rollout")
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            self.resource_pool_to_cls[resource_pool]["ref"] = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")

        all_wg = {}
        wg_kwargs = {}
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            all_wg.update(wg_dict.spawn(prefix_set=class_dict.keys()))

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

    def _save_checkpoint(self):
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None)
        if self.config.trainer.get("remove_previous_ckpt_in_save", False):
            print("Warning: remove_previous_ckpt_in_save is deprecated, set max_actor_ckpt_to_keep=1 instead")
            max_actor_ckpt_to_keep = 1
        self.actor_rollout_wg.save_checkpoint(os.path.join(local_global_step_folder, "actor"), actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        torch.save(self.train_dataloader.state_dict(), os.path.join(local_global_step_folder, "data.pt"))
        with open(os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"), "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        checkpoint_folder = self.config.trainer.default_local_dir
        if not os.path.isabs(checkpoint_folder):
            checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
        global_step_folder = find_latest_ckpt_path(checkpoint_folder)

        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        elif self.config.trainer.resume_mode == "resume_path":
            assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
            assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
            global_step_folder = self.config.trainer.resume_from_path
            if not os.path.isabs(global_step_folder):
                global_step_folder = os.path.join(os.getcwd(), global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        self.global_steps = int(global_step_folder.split("global_step_")[-1])
        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        self.actor_rollout_wg.load_checkpoint(os.path.join(global_step_folder, "actor"), del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            self.train_dataloader.load_state_dict(torch.load(dataloader_local_path, weights_only=False))
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        attention_mask = batch.batch["attention_mask"]
        global_seqlen_lst = attention_mask.view(attention_mask.shape[0], -1).sum(-1).tolist()
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=self.actor_rollout_wg.world_size, equal_size=True)
        batch.reorder(torch.tensor([j for partition in global_partition_lst for j in partition]))
        metrics.update(log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix))

    def fit(self):
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        if "wandb" in logger.logger:
            print(f"wandb run id: {logger.logger['wandb'].run.id}")

        self.global_steps = 0
        self._load_checkpoint()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")
        self.global_steps += 1
        last_val_metrics = None
        spar_cfg = self.config.algorithm.spar
        actor_cfg = self.config.actor_rollout_ref.actor

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                gen_batch = _pop_gen_batch(DataProto.from_single_dict(batch_dict))
                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # rollout + subgoal beliefs (one extra LLM call on the actor's rollout engine)
                    with _timer("gen", timing_raw):
                        batch = self.traj_collector.multi_turn_loop(gen_batch=gen_batch, actor_rollout_wg=self.actor_rollout_wg,
                                                                    envs=self.envs, is_train=True)

                    batch.batch['step_rewards'] = core_spar.compute_graphgpo_step_returns(
                        batch,
                        gamma=self.config.algorithm.gamma,
                        normalize_distance=spar_cfg.get("normalize_distance", False),
                        enable_similarity=spar_cfg.get("enable_similarity", False),
                        similarity_thresh=spar_cfg.get("similarity_thresh", 0.95),
                    )
                    batch.batch["response_mask"] = compute_response_mask(batch)
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    with _timer("adv", timing_raw):
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor
                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        if actor_cfg.get('use_invalid_action_penalty', True):
                            batch, invalid_metrics = apply_invalid_action_penalty(batch, invalid_action_penalty_coef=actor_cfg.invalid_action_penalty_coef)
                            metrics.update(invalid_metrics)

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        batch = compute_advantage(
                            batch,
                            step_advantage_w=spar_cfg.get("step_advantage_w", 1.0),
                            episode_advantage_w=spar_cfg.get("episode_advantage_w", 1.0),
                            advantage_mode=spar_cfg.get("mode", "mean_std_norm"),
                        )

                    batch = adjust_batch(self.config, batch)
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropy_loss = agg_loss(loss_mat=old_log_prob.batch["entropys"], loss_mask=batch.batch["response_mask"],
                                                loss_agg_mode=actor_cfg.loss_agg_mode)
                        metrics["actor/entropy_loss"] = entropy_loss.detach().item()
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            response_mask = compute_response_mask(batch)
                            diff = torch.abs(torch.exp(batch.batch["rollout_log_probs"]) - torch.exp(batch.batch["old_log_probs"]))
                            diff = torch.masked_select(diff, response_mask.bool())
                            metrics.update({
                                "training/rollout_probs_diff_max": torch.max(diff).detach().item(),
                                "training/rollout_probs_diff_mean": torch.mean(diff).detach().item(),
                                "training/rollout_probs_diff_std": torch.std(diff).detach().item(),
                            })

                    if self.use_reference_policy:
                        with _timer("ref", timing_raw):
                            wg = self.actor_rollout_wg if self.ref_in_actor else self.ref_policy_wg
                            batch = batch.union(wg.compute_ref_log_prob(batch))

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))

                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update({"training/global_step": self.global_steps, "training/epoch": epoch})
                metrics.update(compute_data_metrics(batch=batch, use_critic=False))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=self.resource_pool_manager.get_n_gpus()))
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
