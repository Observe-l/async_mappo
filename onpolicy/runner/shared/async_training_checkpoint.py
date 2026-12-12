"""Save and restore shared asynchronous MAPPO at completed episode boundaries."""

import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch


_NORMALIZER_FIELDS = ("running_mean", "running_mean_sq", "debiasing_term")


def _config(args):
    ignored = {"latest_checkpoint", "resume_checkpoint", "num_env_steps", "log_interval", "save_interval"}
    return {key: value for key, value in vars(args).items() if key not in ignored}


def _normalizers(trainer):
    return {
        name: normalizer for name in ("value_normalizer", "policy_value_normalizer")
        if (normalizer := getattr(trainer, name, None)) is not None
    }


def save(path, runner, next_episode, total_transitions, updates, batch_rewards):
    policy = runner.trainer.policy
    state = {
        "version": 1, "config": _config(runner.all_args),
        "num_env_steps": runner.num_env_steps,
        "next_episode": next_episode, "total_transitions": total_transitions,
        "updates": updates, "max_rewards": runner.max_rewards,
        "batch_rewards": batch_rewards, "chunks": runner.episode_batch.chunks,
        "batch_transitions": runner.episode_batch.transitions,
        "actor": policy.actor.state_dict(), "critic": policy.critic.state_dict(),
        "actor_optimizer": policy.actor_optimizer.state_dict(),
        "critic_optimizer": policy.critic_optimizer.state_dict(),
        "normalizers": {
            name: {field: getattr(normalizer, field).detach().cpu() for field in _NORMALIZER_FIELDS}
            for name, normalizer in _normalizers(runner.trainer).items()
        },
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.random.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if runner.device.type == "cuda" else [],
        "environments": [(env.path, env.episode_num) for env in runner.envs.envs],
        "best_model_dir": runner.save_dir,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        staged = Path(temp.name)
        try:
            torch.save(state, temp)
            temp.flush()
            os.fsync(temp.fileno())
            # Keep the previous checkpoint intact if serialization is interrupted.
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def restore(path, runner, episodes):
    # The full state contains Python and NumPy objects. Load only trusted files.
    state = torch.load(path, map_location="cpu", weights_only=False)
    state["config"].setdefault("unload_reward_coefficient", 0.5)
    if state["version"] != 1 or state["config"] != _config(runner.all_args):
        raise ValueError(f"Checkpoint does not match this training configuration: {path}")
    if state["next_episode"] > episodes:
        raise ValueError("Requested episode budget is below the checkpoint progress")
    if runner.use_linear_lr_decay and state["num_env_steps"] != runner.num_env_steps:
        raise ValueError("Changing the episode budget would change the resumed learning-rate schedule")

    policy = runner.trainer.policy
    policy.actor.load_state_dict(state["actor"])
    policy.critic.load_state_dict(state["critic"])
    policy.actor_optimizer.load_state_dict(state["actor_optimizer"])
    policy.critic_optimizer.load_state_dict(state["critic_optimizer"])
    for name, normalizer in _normalizers(runner.trainer).items():
        for field, value in state["normalizers"][name].items():
            getattr(normalizer, field).copy_(value)

    runner.max_rewards = state["max_rewards"]
    runner.episode_batch.chunks = state["chunks"]
    runner.episode_batch.transitions = state["batch_transitions"]
    runner.save_dir = state["best_model_dir"]
    Path(runner.save_dir).mkdir(parents=True, exist_ok=True)
    for env, (env_path, episode) in zip(runner.envs.envs, state["environments"]):
        env.path = env_path
        env.episode_num = episode

    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.random.set_rng_state(state["torch_rng"])
    if runner.device.type == "cuda" and state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["next_episode"], state["total_transitions"], state["updates"], state["batch_rewards"]
