"""
train_dqn.py - DQN voor car_sim.py
Slaat een model op in ./models/ telkens als het record wordt gebroken.

Gebruik:  python train_dqn.py
Output:   models/car_agent_ep<XXXX>_r<reward>.pt
          models/best.pt   (altijd de huidige recordhouder)
"""
import math
import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import glob
from car_game import CarEnv

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# --------------------------------------------------------------------------- #
# Netwerk
# --------------------------------------------------------------------------- #
class QNet(nn.Module):
    def __init__(self, n_obs=3, n_actions=7, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- #
# Replay buffer
# --------------------------------------------------------------------------- #
class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (torch.tensor(np.array(s), dtype=torch.float32, device=DEVICE),
                torch.tensor(a, dtype=torch.long, device=DEVICE),
                torch.tensor(r, dtype=torch.float32, device=DEVICE),
                torch.tensor(np.array(s2), dtype=torch.float32, device=DEVICE),
                torch.tensor(d, dtype=torch.float32, device=DEVICE))

    def __len__(self):
        return len(self.buf)


def _prune_models(keep=10):
    """Verwijdert de oudste car_agent_*.pt bestanden zodat er max `keep` overblijven.
    'best.pt' wordt nooit aangeraakt."""
    files = glob.glob(os.path.join(MODEL_DIR, "car_agent_*.pt"))
    if len(files) <= keep:
        return
    # oudste eerst (laagste mtime)
    files.sort(key=os.path.getmtime)
    for old in files[: len(files) - keep]:
        try:
            os.remove(old)
            #print(f"  – oud model verwijderd: {os.path.basename(old)}")
        except OSError as e:
            print(f"  ! kon {old} niet verwijderen: {e}")
# --------------------------------------------------------------------------- #
# Opslaan van een record
# --------------------------------------------------------------------------- #
def save_record(qnet, n_obs, n_actions, episode, reward, tag):
    """Slaat zowel een getagde kopie als models/best.pt op."""
    ckpt = {
        "state_dict": qnet.state_dict(),
        "n_obs": int(n_obs),
        "n_actions": int(n_actions),
        "episode": int(episode),
        "reward": float(reward),        # <-- float() i.p.v. np.float64
    }
    # 1) gearchiveerde kopie met episode + reward in de naam
    fname = f"car_agent_ep{episode:04d}_r{reward:.2f}.pt"
    torch.save(ckpt, os.path.join(MODEL_DIR, fname))
    # 2) 'best.pt' altijd overschrijven met de huidige recordhouder
    torch.save(ckpt, os.path.join(MODEL_DIR, "best.pt"))
    print(f"  ★ nieuw record ({tag}): {reward:.2f}  ->  {MODEL_DIR}/{fname}")
    _prune_models(10)
    


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(
    episodes=1000000,
    gamma=0.99,
    lr=1e-3,
    batch_size=64,
    buffer_size=50_000,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay_steps=30_000,
    target_sync=500,
    max_steps=600,
    max_steps_growth=1,     # <-- nieuw: per episode erbij
    avg_window=50,          # variant B: gemiddelde over laatste N eps
    use_avg_record=True,    # True = variant B, False = variant A

):
    env = CarEnv(dt=0.05, max_steps=max_steps, terminate_on_collision=True,random_walls=True)
    obs, _ = env.reset()
    n_obs, n_actions = len(obs), len(env.DISCRETE_ACTIONS)

    qnet = QNet(n_obs, n_actions).to(DEVICE)
    target = QNet(n_obs, n_actions).to(DEVICE)
    target.load_state_dict(qnet.state_dict())
    opt = optim.Adam(qnet.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()
    buf = ReplayBuffer(buffer_size)

    global_step = 0
    best_single = -math.inf          # variant A
    best_avg = -math.inf             # variant B
    recent = deque(maxlen=avg_window)

    for ep in range(episodes):
        env.max_steps = max_steps + ep * max_steps_growth
        obs, _ = env.reset()
        ep_reward, done = 0.0, False
        while not done:
            eps = max(eps_end, eps_start - (eps_start - eps_end) * global_step / eps_decay_steps)
            if random.random() < eps:
                action = random.randrange(n_actions)
            else:
                with torch.no_grad():
                    s = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                    action = int(qnet(s).argmax(dim=1).item())

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            buf.push(obs, action, reward, next_obs, float(done))
            obs = next_obs
            ep_reward += reward
            global_step += 1

            if len(buf) >= batch_size:
                s, a, r, s2, d = buf.sample(batch_size)
                q = qnet(s).gather(1, a.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    q_next = target(s2).max(dim=1).values
                    q_target = r + gamma * (1.0 - d) * q_next
                loss = loss_fn(q, q_target)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(qnet.parameters(), 10.0)
                opt.step()

            if global_step % target_sync == 0:
                target.load_state_dict(qnet.state_dict())
        recent.append(ep_reward / max(1, info["steps"]))
        # ---------------- record-check ----------------
        recent.append(ep_reward)

        if use_avg_record:
            # variant B: pas zinvol zodra het venster vol is
            if len(recent) == avg_window:
                avg = sum(recent) / avg_window
                if avg > best_avg:
                    best_avg = avg
                    save_record(qnet, n_obs, n_actions, ep + 1, avg,
                                tag=f"gem.{avg_window} eps")
        else:
            # variant A: beste enkele episode
            if ep_reward > best_single:
                best_single = ep_reward
                save_record(qnet, n_obs, n_actions, ep + 1, ep_reward,
                            tag="enkele ep")

        if (ep + 1) % 20 == 0:
            avg_str = f"{sum(recent)/len(recent):.2f}" if recent else "-"
            print(f"ep {ep+1:4d} | reward {ep_reward:8.2f} | gem {avg_str:>8} "
                  f"| eps {eps:.3f} | steps {info['steps']}")

    env.close()


if __name__ == "__main__":
    train()