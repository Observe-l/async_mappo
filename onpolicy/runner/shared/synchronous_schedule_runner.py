"""Fixed-clock Scania MAPPO with actor decisions only for ready trucks."""
from copy import copy

import numpy as np
import torch

from onpolicy.runner.shared.schedule_runner import ScheduleRunner, _t2n
from onpolicy.utils.async_episode_batch import AsyncEpisodeBatch
from onpolicy.utils.shared_buffer import SharedReplayBuffer


class SynchronousScheduleRunner(ScheduleRunner):
    def __init__(self, config):
        super().__init__(config)
        args = copy(self.all_args)
        seconds = args.scania_episode_hours * 3600
        args.episode_length = (seconds + args.dispatch_interval_seconds - 1) // args.dispatch_interval_seconds
        self.buffer = SharedReplayBuffer(args, self.num_agents, self.envs.observation_space[0],
                                         self.envs.share_observation_space[0], self.envs.action_space[0])
        # The centralized observation is identical for all trucks at a given tick.
        shared = self.buffer.share_obs["global_obs"]
        self.shared_clock = np.zeros_like(shared[:, :, :1])
        self.buffer.share_obs["global_obs"] = np.broadcast_to(self.shared_clock, shared.shape)
        self.acted = np.zeros_like(self.buffer.rewards, dtype=bool)
        self.critic_batch = AsyncEpisodeBatch(self.trainer.data_chunk_length)

    @torch.no_grad()
    def collect_episode(self):
        self.async_control.reset()
        self.trainer.prep_rollout()
        policy = self.trainer.policy
        obs = self.envs.reset()[0]
        latest = np.zeros_like(self.buffer.obs["global_obs"][0, 0])
        decisions = np.zeros((1, self.num_agents), dtype=np.int32)
        rewards_total = np.zeros((1, self.num_agents, 1))
        actor_state = np.zeros_like(self.buffer.rnn_states[0, 0])
        critic_state = np.zeros_like(actor_state)
        mask = np.zeros((self.num_agents, 1), dtype=np.float32)
        for k in range(self.buffer.episode_length):
            ready = sorted(obs)
            for agent in ready:
                latest[agent] = obs[agent]
            local = self.buffer.obs["global_obs"][k, 0]
            local[:] = latest
            self.shared_clock[k, 0, 0] = latest.reshape(-1)
            self.buffer.rnn_states[k, 0] = actor_state
            self.buffer.rnn_states_critic[k, 0] = critic_state
            self.buffer.masks[k, 0] = mask
            self.acted[k, 0].fill(False)
            self.acted[k, 0, ready] = True
            action_buf = self.buffer.actions[k, 0]
            log_buf = self.buffer.action_log_probs[k, 0]
            action_buf.fill(0)
            log_buf.fill(0)
            if ready:
                action, log_prob, state = policy.actor(local[ready], actor_state[ready], mask[ready])
                action_buf[ready] = _t2n(action)
                log_buf[ready] = _t2n(log_prob)
                actor_state[ready] = _t2n(state)
                decisions[0, ready] += 1

            # One shared value and hidden state: identical input/history for all trucks.
            value, state = policy.critic(self.shared_clock[k, 0], critic_state[:1], mask[:1])
            self.buffer.value_preds[k, 0] = _t2n(value)
            critic_state[:] = _t2n(state)
            actions = {agent: int(action_buf[agent, 0]) for agent in ready}
            batch_obs, reward, done, infos = self.envs.step([actions])
            obs = batch_obs[0]
            self.buffer.rewards[k] = reward
            self.buffer.transition_seconds[k] = infos[0]["step_length"]
            rewards_total += reward
            terminal = done.all() or decisions.max() >= self.max_steps
            self.buffer.masks[k + 1].fill(0 if terminal else 1)
            if terminal:
                self.clock_counts = np.full_like(decisions, k + 1)
                return rewards_total, decisions
            mask.fill(1)
        raise RuntimeError("Synchronous Scania horizon did not terminate")

    def append_episode(self, counts):
        self.critic_batch.append(self.buffer, self.clock_counts, self.trainer.value_normalizer,
                                 acted=self.acted, actor_batch=self.episode_batch)

    def update_episode_batch(self):
        self.trainer.prep_training()
        count = self.trainer.num_mini_batch
        self.trainer.train_minibatches(self.episode_batch.minibatches(count),
                                       generate_critic=self.critic_batch.minibatches(count))

    def clear_episode_batch(self):
        super().clear_episode_batch()
        self.critic_batch.clear()
