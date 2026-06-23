
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import gymnasium as gym
import matplotlib.pyplot as plt
from collections import deque

ENV_NAME     = "CartPole-v1"
MAX_STEPS    = 500        # max steps per episode (500 = solved)
 
# Training
EPISODES     = 1000        
BATCH_SIZE   = 64        
GAMMA        = 0.99      
                          # 0 = only care about immediate reward
                          # 1 = care equally about all future rewards
 

EPS_START    = 1.0        # start fully random (explore everything)
EPS_END      = 0.01       # end mostly greedy (exploit what we learned)
EPS_DECAY    = 0.997      
 
# Memory
MEMORY_SIZE  = 10000      # how many past experiences to remember
MIN_MEMORY   = 1000       # don't train until we have this many memories
 
# Network
LEARNING_RATE = 0.001
TARGET_UPDATE = 10        # update target network every N episodes
 
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")
 
 
env = gym.make(ENV_NAME)
STATE_DIM  = env.observation_space.shape[0]   # 4
ACTION_DIM = env.action_space.n               # 2
print(f"\nEnvironment: {ENV_NAME}")
print(f"State dimensions  : {STATE_DIM}  (cart pos, cart vel, pole angle, pole vel)")
print(f"Action dimensions : {ACTION_DIM} (left, right)")
 

 
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)   # output: Q-value for each action
        )
 
    def forward(self, x):
        return self.network(x)
 
 


 
policy_net = DQN(STATE_DIM, ACTION_DIM).to(DEVICE)
target_net = DQN(STATE_DIM, ACTION_DIM).to(DEVICE)
target_net.load_state_dict(policy_net.state_dict())  # start identical
target_net.eval()   # target net is never trained directly
 
optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
criterion = nn.MSELoss()
 
print(f"\nPolicy network parameters: "
      f"{sum(p.numel() for p in policy_net.parameters()):,}")
 

 
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)   # auto-removes oldest when full
 
    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
 
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
 
    def __len__(self):
        return len(self.memory)
 
memory = ReplayMemory(MEMORY_SIZE)
 
 
def select_action(state, epsilon):
    if random.random() < epsilon:
        return env.action_space.sample()   # random action
    else:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            q_values = policy_net(state_tensor)
            return q_values.argmax().item()  # best action
 
 
def train_step():
    if len(memory) < MIN_MEMORY:
        return None
 
    # Sample random batch from memory
    batch = memory.sample(BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)
 
    states      = torch.FloatTensor(np.array(states)).to(DEVICE)
    actions     = torch.LongTensor(actions).to(DEVICE)
    rewards     = torch.FloatTensor(rewards).to(DEVICE)
    next_states = torch.FloatTensor(np.array(next_states)).to(DEVICE)
    dones       = torch.FloatTensor(dones).to(DEVICE)
 
    # Current Q values: Q(state, action) for the actions we took
    current_q = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
 
    # Target Q values: reward + gamma * max Q(next_state)
    with torch.no_grad():
        next_q      = target_net(next_states).max(1)[0]
        target_q    = rewards + GAMMA * next_q * (1 - dones)
 
    loss = criterion(current_q, target_q)
 
    optimizer.zero_grad()
    loss.backward()
    # Clip gradients to prevent exploding gradients
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
    optimizer.step()
 
    return loss.item()
 
 
 
scores        = []          # score per episode
avg_scores    = []          # rolling average (100 episodes)
epsilon       = EPS_START
best_avg      = 0.0
solved        = False
 
print("\n--- Training started ---\n")
 
for episode in range(1, EPISODES + 1):
    state, _ = env.reset()
    score     = 0
 
    for step in range(MAX_STEPS):
        # Pick action
        action = select_action(state, epsilon)
 
        # Take action in environment
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
 
        # Store experience
        memory.push(state, action, reward, next_state, float(done))
 
        # Train
        train_step()
 
        state  = next_state
        score += reward
 
        if done:
            break
 
    # Decay epsilon (less random over time)
    epsilon = max(EPS_END, epsilon * EPS_DECAY)
 
    scores.append(score)
    avg_score = np.mean(scores[-100:])   # rolling 100-episode average
    avg_scores.append(avg_score)
 
    # Update target network periodically
    if episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())
 
    # Print progress
    if episode % 50 == 0:
        print(f"Episode {episode:4d} | Score: {score:6.1f} | "
              f"Avg(100): {avg_score:6.1f} | Epsilon: {epsilon:.3f}")
 
    # Check if solved
    if avg_score >= 475 and not solved:
        print(f"\n✓ SOLVED at episode {episode}! "
              f"Average score: {avg_score:.1f}\n")
        solved = True
        torch.save(policy_net.state_dict(), "dqn_cartpole.pth")
 
print(f"\n--- Training complete ---")
print(f"Final avg score (last 100 episodes): {avg_scores[-1]:.1f}")
if not solved:
    torch.save(policy_net.state_dict(), "dqn_cartpole.pth")
print("Model saved to dqn_cartpole.pth")
 

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
 
ax1.plot(scores, alpha=0.4, color='steelblue', label='Episode score')
ax1.plot(avg_scores, color='steelblue', linewidth=2, label='Avg (100 ep)')
ax1.axhline(y=475, color='green', linestyle='--', label='Solved threshold (475)')
ax1.set_title("DQN CartPole — Training Progress")
ax1.set_xlabel("Episode")
ax1.set_ylabel("Score")
ax1.legend()
 
# Epsilon decay curve
epsilons = [max(EPS_END, EPS_START * (EPS_DECAY ** i)) for i in range(EPISODES)]
ax2.plot(epsilons, color='orange')
ax2.set_title("Epsilon Decay (exploration → exploitation)")
ax2.set_xlabel("Episode")
ax2.set_ylabel("Epsilon")
 
plt.tight_layout()
plt.savefig("dqn_training.png", dpi=150)
print("Saved dqn_training.png")
 

 
print("\n--- Testing trained agent ---")
test_env = gym.make(ENV_NAME)
test_scores = []
 
for ep in range(5):
    state, _ = test_env.reset()
    score = 0
    for _ in range(MAX_STEPS):
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            action  = policy_net(state_t).argmax().item()
        state, reward, terminated, truncated, _ = test_env.step(action)
        score += reward
        if terminated or truncated:
            break
    test_scores.append(score)
    print(f"  Test episode {ep+1}: score = {score:.0f}")
 
print(f"\nAverage test score: {np.mean(test_scores):.1f} / 500")
print("(500 = perfect — held the pole up for the entire episode)")
 
print("\nAll done! Files saved:")
print("  dqn_training.png  — score over training + epsilon decay")
print("  dqn_cartpole.pth  — saved model weights")