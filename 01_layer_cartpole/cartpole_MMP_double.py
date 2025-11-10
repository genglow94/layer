import gymnasium as gym
import torch
import torch.optim as optim
import numpy as np
import random
import matplotlib.pyplot as plt
import time
from MMP import MaxMinQNet
from prioritized_replay_buffer import PrioritizedReplayBuffer
import torch.nn.functional as F

# ======== ハイパーパラメータ ========
batch_size = 64
gamma = 0.99
epsilon_decay = 0.995
min_epsilon = 0.01
target_update_freq = 5
num_episodes = 2000
lr = 5e-4
num_seeds = 5  # 各設定を3回ずつ実行して平均を取る

# ======== 比較設定 ========
models = {
    "With Normalization": True,
    "Without Normalization": False
}

# ======== 環境設定 ========
env = gym.make("CartPole-v1", render_mode="None")
obs_dim = env.observation_space.shape[0]
n_actions = env.action_space.n

results = {}

for label, use_norm in models.items():
    print(f"\n===== 実験開始: {label} =====")
    all_runs = []

    for seed in range(num_seeds):
        print(f"\n--- Run {seed+1}/{num_seeds} ---")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        q_net = MaxMinQNet(obs_dim, n_actions)
        target_net = MaxMinQNet(obs_dim, n_actions)
        target_net.load_state_dict(q_net.state_dict())
        optimizer = optim.Adam(q_net.parameters(), lr=lr)
        buffer = PrioritizedReplayBuffer(20000)

        epsilon = 1.0
        episode_rewards = []
        avg100_list = []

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

                buffer.push(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward

                # 学習処理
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
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            # ===== 正規化（あり設定のみ実施） =====
            if use_norm and episode % 50 == 0 and len(buffer) >= batch_size:
                states_batch, _, _, _, _, _, _ = buffer.sample(batch_size, 0.4)
                D = torch.FloatTensor(states_batch)

                f_func_min = lambda x: q_net.max1(q_net.fc_in(x))
                g_func_min = lambda x: q_net.min1(f_func_min(x))
                q_net.min1.restricted_normalize(D, f_func_min, g_func_min)

            # epsilon decay & target更新
            epsilon = max(min_epsilon, epsilon * epsilon_decay)
            if episode % target_update_freq == 0:
                target_net.load_state_dict(q_net.state_dict())

            episode_rewards.append(total_reward)
            avg100 = np.mean(episode_rewards[-100:])
            avg100_list.append(avg100)

            if episode % 50 == 0:
                print(f"Episode {episode}: Avg100 reward = {avg100:.2f}")

        all_runs.append(avg100_list)

    # 各設定で平均をとる
    min_len = min(len(r) for r in all_runs)
    avg_curve = np.mean([r[:min_len] for r in all_runs], axis=0)
    results[label] = avg_curve

env.close()

# ======== グラフ表示 ========
plt.figure(figsize=(10,5))
for name, rewards in results.items():
    plt.plot(rewards, label=name)
plt.xlabel("Episode")
plt.ylabel("Avg100 reward")
plt.title("Effect of Normalization in MMP-NN (CartPole-v1)")
plt.legend()
plt.grid()
plt.show()
