from tqdm import tqdm
from microgrid.microgrid_constr import MicroGridConstr, GridComponent, SimpleBattery
from microgrid.microgrid_constr import MicroGridConstr
import numpy as np
import pandas as pd
from stable_baselines3.common.env_checker import check_env

from stable_baselines3 import PPO, DDPG, SAC

model_pv = "model_17-10-2025_11-10"
model_load = "model_20-10-2025_13-05"
units = 256
layers = 2

env = MicroGridConstr(render_mode=None,
                      pv_forecaster_dir=f"../forecaster/models/{model_pv}/units{units}_layers{layers}",
                      pv_forecaster_config=f"../forecaster/models/{model_pv}/units{units}_layers{layers}/config_used.yaml",
                      load_forecaster_dir=f"../forecaster/models/{model_load}/units{units}_layers{layers}",
                      load_forecaster_config=f"../forecaster/models/{model_load}/units{units}_layers{layers}/config_used.yaml",
                      episode_length=96)

check_env(env, warn=True)
ppo = PPO("MultiInputPolicy", env, verbose=1, policy_kwargs=dict(net_arch=[32]))
# ddpg = DDPG("MultiInputPolicy", env, verbose=1, policy_kwargs=dict(net_arch=[32]))
# sac = SAC("MultiInputPolicy", env, verbose=1, policy_kwargs=dict(net_arch=[32]))
ppo.learn(total_timesteps=5, log_interval=4, progress_bar=True)
# ddpg.learn(total_timesteps=50000, log_interval=1024, progress_bar=True)
# sac.learn(total_timesteps=50000, log_interval=2048, progress_bar=True)

print('finished training')

env.render_mode = "human"

episode_length = 96
all_episode_rewards = []


def evaluate(env, policy=None, gamma=1., n_episodes=3):
    for episode in tqdm(range(n_episodes)):
        episode_rewards = []
        done = False
        discounter = 1.
        obs, _ = env.reset()
        print('gg')  # obs, info =

        # play one episode
        while not done:
            action, _ = policy.predict(obs)
            # action = np.random.randint(-36, 37)
            obs, reward, terminated, truncated, _ = env.step(action)

            env.render(action)

            # update the agent
            # agent.update(obs, action, reward, terminated, next_obs)

            # update if the environment is done and the current obs
            done = terminated or truncated
            episode_rewards.append(reward * discounter)  # compute discounted reward
            discounter *= gamma

        all_episode_rewards.append(sum(episode_rewards))

    mean_episode_reward = np.mean(all_episode_rewards)
    std_episode_reward = np.std(all_episode_rewards) / np.sqrt(n_episodes - 1)
    print("Mean reward:", mean_episode_reward,
          "Std reward:", std_episode_reward,
          "Num episodes:", n_episodes)

    return mean_episode_reward, std_episode_reward


mean_ppo, std_ppo = evaluate(env, ppo)
# mean_ddpg, std_ddpg = evaluate(env, ddpg)
# mean_sac, std_sac = evaluate(env, sac)
