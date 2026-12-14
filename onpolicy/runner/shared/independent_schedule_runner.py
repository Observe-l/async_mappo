"""Independent recurrent PPO learners on Scania's asynchronous decisions."""
from pathlib import Path

import numpy as np
import torch

from onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy import R_MAPPOPolicy
from onpolicy.algorithms.r_mappo.r_mappo import R_MAPPO
from onpolicy.runner.shared.schedule_runner import ScheduleRunner
from onpolicy.utils.async_episode_batch import AsyncEpisodeBatch


class IndependentScheduleRunner(ScheduleRunner):
    def __init__(self, config):
        super().__init__(config)
        self.learners = [self.trainer]
        for agent in range(1, self.num_agents):
            obs = self.envs.observation_space[agent]
            policy = R_MAPPOPolicy(self.all_args, obs, obs, self.envs.action_space[agent], self.device)
            self.learners.append(R_MAPPO(self.all_args, policy, self.device))
        self.independent_batches = [AsyncEpisodeBatch(self.trainer.data_chunk_length)
                                    for _ in self.learners]

    def _convert(self, dict_obs):
        obs, _ = super()._convert(dict_obs)
        return obs, obs

    def policy_actions(self, agents, *inputs):
        outputs = []
        for row, (_, agent, _) in enumerate(agents):
            trainer = self.learners[agent]
            trainer.prep_rollout()
            outputs.append(trainer.policy.get_actions(*(item[row:row + 1] for item in inputs)))
        return tuple(torch.cat(items) for items in zip(*outputs))

    def decay_learning_rate(self, episode, episodes):
        for trainer in self.learners:
            trainer.policy.lr_decay(episode, episodes)

    def append_episode(self, counts):
        self.episode_batch.transitions += int(counts.sum())
        for agent, (batch, trainer) in enumerate(zip(self.independent_batches, self.learners)):
            own = np.zeros_like(counts)
            own[:, agent] = counts[:, agent]
            batch.append(self.buffer, own, trainer.value_normalizer)

    def update_episode_batch(self):
        for batch, trainer in zip(self.independent_batches, self.learners):
            if batch.transitions:
                trainer.prep_training()
                trainer.train_minibatches(batch.minibatches(min(trainer.num_mini_batch, len(batch.chunks))))

    def clear_episode_batch(self):
        super().clear_episode_batch()
        for batch in self.independent_batches:
            batch.clear()

    def save(self):
        for agent, trainer in enumerate(self.learners):
            for name in ("actor", "critic"):
                torch.save(getattr(trainer.policy, name).state_dict(),
                           Path(self.save_dir) / f"{name}_{agent}.pt")
