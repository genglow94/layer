import gymnasium as gym
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from MMP import MaxMinQNet
from prioritized_replay_buffer import PrioritizedReplayBuffer
import random
import matplotlib.pyplot as plt
import time


# ======== ハイパーパラメータ ========
num_seeds = 5  # 5回繰り返す
batch_size = 64
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.995
min_epsilon = 0.01
target_update_freq = 5
num_episodes = 2000
alpha = 0.6
beta = 0.4
beta_increment_per_episode = 0.001
threshold = 475       # 閾値
stable_length = 30    # 何回連続で超えるか
stable_count = 0
converge_episode = None

final_avg_rewards = []
converge_episodes = []

for seed in range(num_seeds):
    print(f"\n=== Run {seed+1} ===")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1", render_mode="None")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    q_net = MaxMinQNet(obs_dim, n_actions)
    target_net = MaxMinQNet(obs_dim, n_actions)
    target_net.load_state_dict(q_net.state_dict())

    optimizer = optim.Adam(q_net.parameters(), lr=5e-4)
    buffer = PrioritizedReplayBuffer(20000)

    epsilon = 1.0
    episode_rewards = []
    avg100_list = []
    stable_count = 0
    converge_episode = None

    start_time = time.time()

    for episode in range(num_episodes):
        state, info = env.reset()
        done = False
        total_reward = 0

        while not done:
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = q_net(state_tensor)
                action = q_values.argmax().item()

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            x, x_dot, theta, theta_dot = next_state
            #shaped_reward = reward - 0.1 * (abs(x) + abs(theta))
            buffer.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

            if len(buffer) >= batch_size:
                states, actions, rewards, next_states, dones, indices, weights = buffer.sample(batch_size, 0.4)

                states_tensor = torch.FloatTensor(states)
                actions_tensor = torch.LongTensor(actions).unsqueeze(1)
                rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1)
                next_states_tensor = torch.FloatTensor(next_states)
                dones_tensor = torch.FloatTensor(dones).unsqueeze(1)
                weights_tensor = torch.FloatTensor(weights).unsqueeze(1)

                q_values = q_net(states_tensor).gather(1, actions_tensor)
                with torch.no_grad():
                    next_actions = q_net(next_states_tensor).argmax(1, keepdim=True)
                    next_q_values = target_net(next_states_tensor).gather(1, next_actions)
                    target = rewards_tensor + gamma * next_q_values * (1 - dones_tensor)

                td_errors = (q_values - target).detach().cpu().numpy().squeeze()
                buffer.update_priorities(indices, td_errors)

                loss = (weights_tensor * (q_values - target).pow(2)).mean()
                #loss = F.smooth_l1_loss(q_values, target, reduction='none')
                #loss = (weights_tensor * loss).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # ======== 正規化（50エピソードごと） ========
        if episode % 50 == 0 and len(buffer) >= batch_size:
           states_batch, _, _, _, _, _, _ = buffer.sample(batch_size, beta)
           D = torch.FloatTensor(states_batch)

        # Min-Plus 正規化
           f_func_min = lambda x: q_net.max1(q_net.fc_in(x))
           g_func_min = lambda x: q_net.min1(f_func_min(x))
           q_net.min1.restricted_normalize(D, f_func_min, g_func_min)

        # Max-Plus 正規化
        #f_func_max = lambda x: q_net.min1(q_net.fc_in(x))
        #g_func_max = lambda x: q_net.max1(f_func_max(x))
        #q_net.max1.restricted_normalize(D, f_func_max, g_func_max)

        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        if episode % target_update_freq == 0:
            target_net.load_state_dict(q_net.state_dict())

        episode_rewards.append(total_reward)
        avg100 = np.mean(episode_rewards[-100:])
        avg100_list.append(avg100)

        if episode % 50 == 0:
           print(f"Episode {episode}: Avg100 reward = {avg100:.2f}")

    # 収束判定
    for i, avg in enumerate(avg100_list):
        if avg >= threshold:
            stable_count += 1
            if stable_count >= stable_length:
                converge_episode = i - stable_length + 1
                break
        else:
            stable_count = 0

    final_avg_rewards.append(avg100_list[-1])
    converge_episodes.append(converge_episode)

    env.close()

    end_time = time.time()
    print(f"Run {seed+1} 完了: 最終平均報酬={avg100_list[-1]:.2f}, 収束エピソード={converge_episode}, 所要時間={end_time-start_time:.1f}s")

# ====== 5回の結果まとめ ======
print("\n=== 5回平均と標準偏差 ===")
print(f"最終平均報酬: 平均={np.mean(final_avg_rewards):.2f}, 標準偏差={np.std(final_avg_rewards):.2f}")
valid_converge = [c for c in converge_episodes if c is not None]
if valid_converge:
    print(f"収束エピソード: 平均={np.mean(valid_converge):.1f}, 標準偏差={np.std(valid_converge):.1f}")
else:
    print("収束なしのrunがすべて")

# ====== 平均学習曲線（簡易） ======
plt.figure(figsize=(10,5))
for rewards in [episode_rewards]:
    plt.plot(avg100_list, label="Avg100 reward", alpha=0.6)
plt.xlabel("Episode")
plt.ylabel("Avg100 reward")
plt.title("Average Learning Curve")
plt.grid()
plt.show()
