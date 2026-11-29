"""
agent.py - geladen AI-agent voor car_sim.py
"""
import random
import torch
import torch.nn as nn
import numpy as np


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


class PytorchAgent:
    """Zelfde interface als SimpleAgent: act(obs) -> actie-index (0..6)."""

    def __init__(self, weights_path="car_agent.pt", epsilon=0.0):
        ckpt = torch.load(weights_path, map_location="cpu")
        self.qnet = QNet(ckpt["n_obs"], ckpt["n_actions"])
        self.qnet.load_state_dict(ckpt["state_dict"])
        self.qnet.eval()
        self.epsilon = epsilon

    @torch.no_grad()
    def act(self, obs):
        if random.random() < self.epsilon:
            return random.randrange(7)
        s = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        return int(self.qnet(s).argmax(dim=1).item())