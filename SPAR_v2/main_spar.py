"""Entry point: python -m SPAR_v2.main_spar <hydra overrides> (config: SPAR_v2/config/spar_trainer.yaml)."""
import hydra
import ray
from omegaconf import OmegaConf

from verl.trainer.constants_ppo import get_ppo_ray_runtime_env


@hydra.main(config_path="config", config_name="spar_trainer", version_base=None)
def main(config):
    if not ray.is_initialized():
        ray_init_kwargs = config.get("ray_init", {})
        runtime_env = OmegaConf.merge(get_ppo_ray_runtime_env(), ray_init_kwargs.get("runtime_env", {}))
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))
    ray.get(TaskRunner.remote().run.remote(config))


@ray.remote(num_cpus=1)
class TaskRunner:
    def run(self, config):
        from pprint import pprint

        import torch
        from torch.utils.data import RandomSampler, SequentialSampler

        from agent_system.reward_manager import EpisodeRewardManager
        from verl.single_controller.ray import RayWorkerGroup
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
        from verl.utils.fs import copy_to_local
        from verl.workers.fsdp_workers import ActorRolloutRefWorker

        from SPAR_v2.rollout_loop import TrajectoryCollector
        from SPAR_v2.spar_env_manager import make_envs
        from SPAR_v2.spar_ray_trainer import RayPPOTrainer, ResourcePoolManager, Role

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        assert config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"], "SPAR_v2 supports FSDP only"
        assert config.actor_rollout_ref.rollout.n == 1, "In verl, actor_rollout_ref.rollout.n>1 is for GRPO. In verl+env, we keep n=1, and achieve GRPO by env.rollout.n"

        local_path = copy_to_local(config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False))
        envs, val_envs = make_envs(config)

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)
        # text-only run of a model that ships a multimodal processor (e.g. Qwen3.5): keep the plain tokenizer path
        if config.actor_rollout_ref.model.get("text_only", False):
            processor = None

        if config.actor_rollout_ref.rollout.name == "vllm" and config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
            from verl.utils.vllm_utils import is_version_ge
            if not is_version_ge(pkg="vllm", minver="0.7.3"):
                raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")

        global_pool_id = "global_pool"
        role_worker_mapping = {Role.ActorRollout: ray.remote(ActorRolloutRefWorker)}
        mapping = {Role.ActorRollout: global_pool_id}
        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id
        resource_pool_manager = ResourcePoolManager(
            resource_pool_spec={global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes}, mapping=mapping)

        train_dataset = RLHFDataset(data_files=config.data.train_files, tokenizer=tokenizer, processor=processor, config=config.data)
        val_dataset = RLHFDataset(data_files=config.data.val_files, tokenizer=tokenizer, processor=processor, config=config.data)
        if config.data.shuffle:
            generator = torch.Generator()
            generator.manual_seed(config.data.get("seed", 1))
            train_sampler = RandomSampler(data_source=train_dataset, generator=generator)
        else:
            train_sampler = SequentialSampler(data_source=train_dataset)

        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=RayWorkerGroup,
            reward_fn=EpisodeRewardManager(tokenizer=tokenizer, num_examine=0, normalize_by_length=False),
            val_reward_fn=EpisodeRewardManager(tokenizer=tokenizer, num_examine=1, normalize_by_length=False),
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=config.trainer.device,
            traj_collector=TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor),
            envs=envs,
            val_envs=val_envs,
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
