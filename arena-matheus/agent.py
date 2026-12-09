"""Agente do aluno — **modifique este arquivo**.

Contrato obrigatório do torneio (violar = risco de eliminação):

    class Agent:
        def __init__(self, weights_path: str, device: str = "cpu"): ...
        def reset(self, seed: int | None = None) -> None: ...   # opcional
        def act(self, obs: numpy.ndarray) -> int: ...

- `obs` é `float32` com forma `(41, 15, 15)` e valores em `[-1, 1]`.
- `act` devolve um inteiro de `0` a `80` (movimento × tiro; upgrade é
  automático no torneio).
- O agente não pode ler/escrever arquivos fora da própria pasta, abrir
  rede, criar subprocessos, alterar o jogo/runner nem usar informação
  privilegiada. Cada ação deve ser rápida (orçamento de tempo do torneio).
- `reset(seed)` será chamado no início de cada partida; use-o para semear
  seu gerador aleatório.
- O aluno **deve** alterar a rede e o algoritmo de treino. Este arquivo é
  só o ponto de partida; `train.py` mostra um REINFORCE sem baseline.

O ambiente e a observação são congelados: não mude `tankgrid/`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CHANNELS = 41
N_SPATIAL = 16
N_SCALAR = 25
VIEW_SIZE = 15
N_ACTIONS = 81

_DIRS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)


def _ortho_init(module: nn.Module, gain: float = np.sqrt(2.0)) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ResBlock(nn.Module):
    """Bloco residual 2D leve (sem BatchNorm para estabilidade on-policy)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        _ortho_init(self.conv1)
        _ortho_init(self.conv2, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x), inplace=True)
        h = self.conv2(h)
        return F.relu(x + h, inplace=True)


class PolicyNet(nn.Module):
    """Rede Actor-Critic multi-escala (ResNet + FiLM + pooling nos 8 raios)."""

    def __init__(self, n_actions: int = N_ACTIONS):
        super().__init__()
        self.n_actions = int(n_actions)

        # Buffers geométricos fixos (zero parâmetros aprendíveis).
        center = VIEW_SIZE // 2
        ys, xs = torch.meshgrid(
            torch.arange(VIEW_SIZE, dtype=torch.float32),
            torch.arange(VIEW_SIZE, dtype=torch.float32),
            indexing="ij",
        )
        dx = (xs - center) / float(center)
        dy = (ys - center) / float(center)
        dist = torch.maximum(dx.abs(), dy.abs())
        idx_x = (xs - center).to(torch.int64)
        idx_y = (ys - center).to(torch.int64)
        aligned = (
            ((idx_x == 0) | (idx_y == 0) | (idx_x.abs() == idx_y.abs()))
            & ((idx_x != 0) | (idx_y != 0))
        ).to(torch.float32)
        geom = torch.stack([dx, dy, dist, aligned], dim=0).unsqueeze(0)
        self.register_buffer("geom_planes", geom, persistent=False)

        # Índices lineares para extrair os 7 passos ao longo de cada um dos 8 raios.
        ray_indices = []
        for vx, vy in _DIRS:
            ray_indices.append(
                [(center + k * vy) * VIEW_SIZE + (center + k * vx) for k in range(1, center + 1)]
            )
        self.register_buffer(
            "ray_idx", torch.tensor(ray_indices, dtype=torch.int64), persistent=False
        )

        # Ramo escalar (25 escalares do estado do tanque/placar/torres).
        self.scalar_mlp = nn.Sequential(
            nn.Linear(N_SCALAR, 96),
            nn.LayerNorm(96),
            nn.ReLU(inplace=True),
            nn.Linear(96, 96),
            nn.ReLU(inplace=True),
        )
        self.film = nn.Linear(96, 48 * 2)

        # Ramo espacial (16 canais do ambiente + 4 geométricos = 20).
        self.conv_in = nn.Conv2d(N_SPATIAL + 4, 32, kernel_size=3, padding=1)
        self.res15 = ResBlock(32)
        self.down1 = nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=0)
        self.res7 = ResBlock(48)
        self.down2 = nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=0)
        self.proj3 = nn.Conv2d(64, 48, kernel_size=1)

        # Fusão espacial + escalar -> representação latente compartilhada (192).
        # spatial_vec: 48*3*3 (432) + avg_f7 (48) + max_f7 (48) = 528; + 96 = 624.
        self.trunk = nn.Sequential(
            nn.Linear(528 + 96, 192),
            nn.LayerNorm(192),
            nn.ReLU(inplace=True),
            nn.Linear(192, 192),
            nn.ReLU(inplace=True),
        )

        # Codificador por direção (0..8): junta features dos raios + embedding de direção.
        self.dir_proj = nn.Linear(32 * 3, 48)
        self.dir_id = nn.Parameter(torch.zeros(1, 9, 16))
        dir_in_dim = 192 + 48 + 16
        self.move_head = nn.Sequential(
            nn.Linear(dir_in_dim, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, 1),
        )
        self.shoot_head = nn.Sequential(
            nn.Linear(dir_in_dim, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, 1),
        )
        # Interação conjunta (move x shoot) para alinhamento pós-movimento e investidas.
        self.joint_head = nn.Linear(192, 81)

        # Crítico (usado apenas durante o treino PPO).
        self.value_head = nn.Sequential(
            nn.Linear(192, 96),
            nn.ReLU(inplace=True),
            nn.Linear(96, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        _ortho_init(self.conv_in)
        _ortho_init(self.down1)
        _ortho_init(self.down2)
        _ortho_init(self.proj3)
        for seq in (self.scalar_mlp, self.trunk):
            for m in seq:
                _ortho_init(m)
        _ortho_init(self.film, gain=0.1)
        nn.init.zeros_(self.film.bias)
        _ortho_init(self.dir_proj)
        _ortho_init(self.move_head[0])
        _ortho_init(self.move_head[2], gain=0.01)
        _ortho_init(self.shoot_head[0])
        _ortho_init(self.shoot_head[2], gain=0.01)
        _ortho_init(self.joint_head, gain=0.01)
        _ortho_init(self.value_head[0])
        _ortho_init(self.value_head[2], gain=1.0)

    def _encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.dim() == 3:
            obs = obs.unsqueeze(0)
        bsz = obs.shape[0]
        x_sp = obs[:, :N_SPATIAL]
        x_sc = obs[:, N_SPATIAL:, 0, 0]

        sc = self.scalar_mlp(x_sc)
        gamma, beta = self.film(sc).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)

        geom = self.geom_planes.expand(bsz, -1, -1, -1)
        h15 = F.relu(self.conv_in(torch.cat([x_sp, geom], dim=1)), inplace=True)
        h15 = self.res15(h15)

        # Pooling ao longo dos 8 raios + célula central (d=0).
        flat15 = h15.flatten(2)
        rays = flat15[:, :, self.ray_idx]  # (B, 32, 8, 7)
        near1 = rays[:, :, :, 0]
        near3 = rays[:, :, :, :3].amax(dim=-1)
        far7 = rays.amax(dim=-1)
        rays_cat = torch.cat([near1, near3, far7], dim=1).permute(0, 2, 1)  # (B, 8, 96)
        c7 = h15[:, :, 7, 7]
        c0 = torch.cat([c7, c7, c7], dim=-1).unsqueeze(1)  # (B, 1, 96)
        dir_raw = torch.cat([c0, rays_cat], dim=1)  # (B, 9, 96)

        h7 = F.relu(self.down1(h15), inplace=True)
        h7 = self.res7(h7)
        h7 = h7 * (1.0 + gamma) + beta

        h3 = F.relu(self.down2(h7), inplace=True)
        h3 = F.relu(self.proj3(h3), inplace=True)

        avg7 = h7.mean(dim=(2, 3))
        max7 = h7.amax(dim=(2, 3))
        spatial_vec = torch.cat([h3.flatten(1), avg7, max7], dim=-1)
        latent = self.trunk(torch.cat([spatial_vec, sc], dim=-1))
        return latent, dir_raw

    def _actor_logits(self, latent: torch.Tensor, dir_raw: torch.Tensor) -> torch.Tensor:
        bsz = latent.shape[0]
        dir_emb = F.relu(self.dir_proj(dir_raw), inplace=True)
        h_exp = latent.unsqueeze(1).expand(-1, 9, -1)
        dir_id = self.dir_id.expand(bsz, -1, -1)
        dir_in = torch.cat([h_exp, dir_emb, dir_id], dim=-1)

        move_logits = self.move_head(dir_in).squeeze(-1)     # (B, 9)
        shoot_logits = self.shoot_head(dir_in).squeeze(-1)   # (B, 9)
        joint_logits = self.joint_head(latent).view(bsz, 9, 9)
        logits = move_logits.unsqueeze(2) + shoot_logits.unsqueeze(1) + joint_logits
        return logits.reshape(bsz, self.n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        latent, dir_raw = self._encode(obs)
        return self._actor_logits(latent, dir_raw)

    def forward_ac(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Retorna `(logits, value)` numa única passada compartilhada."""
        latent, dir_raw = self._encode(obs)
        logits = self._actor_logits(latent, dir_raw)
        value = self.value_head(latent).squeeze(-1)
        return logits, value


class Agent:
    """Carrega `policy.pt` e joga uma partida."""

    on_policy = True  # o adaptador do torneio amostra em vez de argmax

    def __init__(self, weights_path: str = "checkpoints/policy.pt",
                 device: str = "cpu"):
        self.device = torch.device(device)
        self.weights_path = str(weights_path)
        self.temperature = 0.50
        self.net = PolicyNet().to(self.device)
        state = torch.load(self.weights_path, map_location=self.device,
                           weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self.net.load_state_dict(state)
        self.net.eval()
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(0)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._generator.manual_seed(int(seed))

    @torch.inference_mode()
    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        logits = self.net(x).squeeze(0)
        if greedy:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits / self.temperature, dim=-1)
        action = torch.multinomial(probs, num_samples=1,
                                   generator=self._generator)
        return int(action.item())
