"""Pack completed asynchronous vehicle trajectories for recurrent PPO."""

import numpy as np
import torch


class AsyncEpisodeBatch:
    def __init__(self, chunk_length):
        self.chunk_length = chunk_length
        self.clear()

    def clear(self):
        self.chunks = []
        self.transitions = 0

    def append(self, buffer, counts, value_normalizer):
        length = self.chunk_length
        for (env, agent), count in np.ndenumerate(counts):
            if count == 0:
                continue
            trace = np.s_[:count, env, agent]
            rewards = buffer.rewards[trace]
            values = buffer.value_preds[trace]
            continuation = buffer.masks[1:count + 1, env, agent]
            assert continuation[-1, 0] == 0
            denormalized = value_normalizer.denormalize(values) if value_normalizer is not None else values
            discounts = (buffer.gamma if buffer.transition_seconds is None else
                         np.power(buffer.gamma, buffer.transition_seconds[trace]))
            next_values = np.concatenate((denormalized[1:], np.zeros_like(denormalized[:1])))
            carry = discounts * continuation
            delta = rewards + carry * next_values - denormalized
            advantages = np.empty_like(delta)
            gae = np.zeros_like(delta[0])
            for i in range(count - 1, -1, -1):
                gae = delta[i] + buffer.gae_lambda * carry[i] * gae
                advantages[i] = gae
            returns = advantages + denormalized
            fields = (
                buffer.share_obs["global_obs"][trace], buffer.obs["global_obs"][trace],
                buffer.actions[trace], values, returns, buffer.masks[trace],
                np.ones_like(rewards), buffer.action_log_probs[trace], advantages,
            )
            for start in range(0, count, length):
                chunk = []
                for field in fields:
                    segment = field[start:start + length]
                    padded = np.zeros((length, *segment.shape[1:]), dtype=segment.dtype)
                    padded[:len(segment)] = segment
                    chunk.append(padded)
                self.chunks.append((
                    *chunk,
                    buffer.rnn_states[start, env, agent].copy(),
                    buffer.rnn_states_critic[start, env, agent].copy(),
                ))
            self.transitions += int(count)

    def minibatches(self, num_mini_batch):
        if len(self.chunks) < num_mini_batch:
            raise ValueError("Fewer recurrent chunks than PPO minibatches")
        sequence = [np.stack(field, axis=1) for field in zip(*(chunk[:9] for chunk in self.chunks))]
        share, obs, actions, values, returns, masks, active, log_probs, advantages = sequence
        valid = active.astype(bool)
        mean, std = advantages[valid].mean(), advantages[valid].std()
        advantages[valid] = (advantages[valid] - mean) / (std + 1e-5)
        states = np.stack([chunk[9] for chunk in self.chunks])
        critic_states = np.stack([chunk[10] for chunk in self.chunks])

        def generate():
            for indices in np.array_split(torch.randperm(len(self.chunks)).numpy(), num_mini_batch):
                def flat(field):
                    return field[:, indices].reshape(-1, *field.shape[2:])

                yield ({"global_obs": flat(share)}, {"global_obs": flat(obs)},
                       states[indices], critic_states[indices], flat(actions), flat(values),
                       flat(returns), flat(masks), flat(active), flat(log_probs),
                       flat(advantages), None)

        return generate
