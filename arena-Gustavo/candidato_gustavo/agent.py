"""Agente CNN + PPO do Gustavo. Na inferência usa SOMENTE obs e os pesos.
Contrato: Agent(weights_path, device), reset(seed), act(obs) -> int em 0..80.
Sem acesso ao motor, rede, subprocessos ou arquivos adicionais na inferência.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

N_CHANNELS = 41
N_SPATIAL = 16
VIEW_SIZE = 15
N_ACTIONS = 81
ARCHITECTURE = "gustavo_cnn_ppo_v1"


class PolicyNet(nn.Module):
    """CNN 2D para o mapa + MLP para escalares, com ator e crítico.
    Preserva a posição: achata as features, em vez de fazer média espacial.
    """
    def __init__(self, n_actions: int = N_ACTIONS):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.scalars = nn.Sequential(nn.Linear(25, 32), nn.ReLU())
        self.shared = nn.Sequential(nn.Linear(32 * 4 * 4 + 32, 128), nn.ReLU())
        self.actor = nn.Linear(128, n_actions)
        self.critic = nn.Linear(128, 1)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        spatial = self.spatial(obs[:, :N_SPATIAL])
        scalars = self.scalars(obs[:, N_SPATIAL:, 0, 0])
        return self.shared(torch.cat((spatial, scalars), dim=1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.features(obs))

    def actor_critic(self, obs: torch.Tensor):
        features = self.features(obs)
        return self.actor(features), self.critic(features).squeeze(-1)


class Agent:
    """Uma política atende aos três tanques, sem memória entre decisões."""
    on_policy = True

    def __init__(self, weights_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        self.net = PolicyNet().to(self.device)
        payload = torch.load(weights_path, map_location=self.device, weights_only=True)
        if isinstance(payload, dict) and "model" in payload:
            if payload.get("architecture") != ARCHITECTURE:
                raise ValueError("Pesos incompatíveis: use um checkpoint do agente Gustavo CNN PPO.")
            payload = payload["model"]
        self.net.load_state_dict(payload, strict=True)
        self.net.eval()
        self._generator = torch.Generator(device=self.device)
        self.reset(0)

    def reset(self, seed: int | None = None) -> None:
        self._generator.manual_seed(0 if seed is None else int(seed))

    @torch.inference_mode()
    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        if obs.shape != (N_CHANNELS, VIEW_SIZE, VIEW_SIZE):
            raise ValueError(f"Observação inesperada: {obs.shape}")
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.net(x).squeeze(0)
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("A rede produziu valores não finitos.")
        if greedy:
            return int(logits.argmax().item())
        probs = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, 1, generator=self._generator).item())
