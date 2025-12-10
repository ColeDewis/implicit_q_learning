from typing import Dict

import flax.linen as nn
import gym
import numpy as np
import jax.numpy as jnp
import jax


def evaluate(agent: nn.Module, env: gym.Env,
             num_episodes: int) -> Dict[str, float]:
    stats = {'return': [], 'length': []}

    all_q_values = []

    for _ in range(num_episodes):
        observation, done = env.reset(), False

        acts = []
        obs = []

        while not done:
            action = agent.sample_actions(observation, temperature=0.0)
            # q = np.min(agent.critic(action, observation))
            acts.append(action)
            obs.append(observation)
            observation, _, done, info = env.step(action)

        for k in stats.keys():
            stats[k].append(info['episode'][k])

        all_q_values.append(np.min(jax.lax.stop_gradient(agent.critic)(jnp.array(acts), jnp.array(obs)), axis=0))



    for k, v in stats.items():
        stats[k] = np.mean(v)

    mean_q_values = np.mean(all_q_values, axis=0)
    stats["mean_q_vals"] = mean_q_values

    return stats

def eval_q_vals(agent, dataset):
    num_samples = int(dataset.size * 0.2)

    q_values = np.min(jax.lax.stop_gradient(agent.critic)(jnp.array(dataset.actions[:num_samples]), jnp.array(dataset.observations[:num_samples])), axis=0)

    return q_values

