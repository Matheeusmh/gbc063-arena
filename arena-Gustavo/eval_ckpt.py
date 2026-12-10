"""Compara checkpoints com o MESMO avaliador do train.py, mas com mais partidas.

Uso:
    python eval_ckpt.py checkpoints/bc_backup.pt checkpoints/policy.pt checkpoints/last.pt
"""
import sys

import torch

from agent import PolicyNet, N_ACTIONS
from train import evaluate_policy

N_HEUR = 40
N_RAND = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for path in sys.argv[1:]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    net = PolicyNet(N_ACTIONS).to(device)
    net.load_state_dict(state)
    ev = evaluate_policy(net, device, n_heuristic=N_HEUR, n_random=N_RAND)
    print(f"{path}: vs heuristic win={ev['win_heur'] * 100:.1f}% "
          f"draw={ev['draw_heur'] * 100:.1f}% sdiff={ev['sdiff_heur']:+.1f} "
          f"({N_HEUR} partidas) | vs random win={ev['win_rand'] * 100:.0f}% "
          f"sdiff={ev['sdiff_rand']:+.1f}", flush=True)