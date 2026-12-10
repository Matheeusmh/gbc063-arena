"""Clona o HeuristicBot (expert com informação privilegiada) numa PolicyNet
que só enxerga `obs`, usando DAgger.

Fluxo:
  iteração 0: o expert joga (beta=1) e geramos pares (obs, ação do expert).
  iteração i: o aluno joga com probabilidade (1-beta) por passo, o expert
              sempre rotula o estado visitado; agregamos e retreinamos.

O expert usa `game` (privilegiado) APENAS aqui, no treino. O agent.py
entregue no torneio continua usando só `obs`.

Uso:
    python bc_dagger.py --iters 8 --episodes-per-iter 6 --device cuda
Saída: checkpoints/bc_policy.pt (formato {"model": state_dict}, que o
Agent já sabe carregar).

ATENÇÃO: não testado contra o seu tankgrid/. Confira os pontos marcados
com "VERIFICAR".
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from agent import PolicyNet
from tankgrid import TankGridConfig, TankGridGame
from tankgrid.agents import HeuristicBot, RandomBot
from tankgrid.observations import ObservationBuilder, decode_action


def make_expert(seed: int) -> HeuristicBot:
    # Sem ruído: rótulos determinísticos são mais fáceis de imitar.
    return HeuristicBot(seed=seed, farm_until_level=6, retreat_hp=0.35, noise=0.0)


def make_opponent(kind: str, seed: int):
    if kind == "random":
        return RandomBot(seed=seed)
    return HeuristicBot(seed=seed, farm_until_level=6, retreat_hp=0.35, noise=0.05)


@torch.no_grad()
def rollout(cfg, seed, net, beta, opp_kind, device, stride=2,
            greedy=False, collect=True, temperature=1.0, drive_noise=0.05):
    """Joga uma partida. O expert (heurística) rotula os tanques azuis.

    beta = prob. de executar a ação do expert em vez da do aluno.
    Retorna (X, Y, info).
    """
    game = TankGridGame(cfg, seed=seed)
    builder = ObservationBuilder(game, view_size=15)
    game.reset(seed)
    for t in game.tanks:
        t.auto = True  # upgrade automático, igual ao torneio

    expert = make_expert(seed + 1)
    opp = make_opponent(opp_kind, seed + 10_000)
    for bot, s in ((expert, seed + 1), (opp, seed + 10_000)):
        if hasattr(bot, "reset"):
            bot.reset(s)

    rng = random.Random(seed)
    X, Y = [], []
    step = 0
    while not game.done:
        alive = [s for s in range(3) if game.tanks[s].alive]
        actions = {}

        if alive:
            obs = np.stack([builder.observe(game.tanks[s].id) for s in alive])
            labels = []
            for s in alive:
                # VERIFICAR: o HeuristicBot precisa funcionar para o time 0
                # (azul). No train.py ele só é usado no vermelho.
                mv, sh, _ = expert.act(game, game.tanks[s])
                labels.append(int(mv) * 9 + int(sh))

            def drive(label):
                # Ruído só na EXECUÇÃO (como o noise=0.05 do bot oficial,
                # que evita laços). O RÓTULO gravado continua limpo.
                if rng.random() < drive_noise:
                    return rng.randrange(9) * 9 + rng.randrange(9)
                return label

            if net is None:
                chosen = [drive(l) for l in labels]
            else:
                logits = net(torch.as_tensor(obs, dtype=torch.float32, device=device))
                if greedy:
                    stu = logits.argmax(-1)
                else:
                    stu = torch.distributions.Categorical(
                        logits=logits / temperature).sample()
                stu = stu.cpu().numpy().tolist()
                chosen = [drive(labels[i]) if rng.random() < beta else stu[i]
                          for i in range(len(alive))]

            if collect and step % stride == 0:
                X.append(obs.astype(np.float16))
                Y.append(np.asarray(labels, dtype=np.int64))

            for i, s in enumerate(alive):
                actions[game.tanks[s].id] = decode_action(int(chosen[i]), 0)

        for s in range(3):
            tank = game.tanks[3 + s]
            if tank.alive:
                actions[tank.id] = opp.act(game, tank)

        game.step(actions)
        step += 1

    info = {"winner": game.winner, "sdiff": float(game.score[0] - game.score[1])}
    if X:
        return np.concatenate(X), np.concatenate(Y), info
    return (np.zeros((0, 41, 15, 15), np.float16), np.zeros((0,), np.int64), info)


def fit(net, X, Y, epochs, bs, lr, device):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    n = len(X)
    last = 0.0
    for ep in range(epochs):
        perm = np.random.permutation(n)
        tot, correct = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = torch.as_tensor(X[idx].astype(np.float32), device=device)
            yb = torch.as_tensor(Y[idx], device=device)
            logits = net(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(idx)
            correct += int((logits.argmax(-1) == yb).sum())
        last = tot / n
        print(f"    epoch {ep + 1}/{epochs}  loss {last:.4f}  acc {correct / n:.3f}")
    net.eval()
    return last


def evaluate(cfg, net, device, n_eps=8):
    """Avalia como o torneio: amostrando com temperatura 0.5 (igual ao Agent)."""
    net.eval()
    wins, sd = 0, []
    for k in range(n_eps):
        _, _, info = rollout(cfg, 90_000 + k, net, beta=0.0, opp_kind="heuristic",
                             device=device, greedy=False, temperature=0.5,
                             collect=False, drive_noise=0.0)
        wins += int(info["winner"] == 0)
        sd.append(info["sdiff"])
    return wins / n_eps, float(np.mean(sd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--episodes-per-iter", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--stride", type=int, default=2, help="guarda 1 a cada N passos")
    ap.add_argument("--max-samples", type=int, default=120_000)
    ap.add_argument("--opponent", default="heuristic", choices=["heuristic", "random"])
    ap.add_argument("--eval-episodes", type=int, default=20,
                    help="partidas por avaliação (o resultado depende muito da seed)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="checkpoints/bc_policy.pt")
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg = TankGridConfig()  # VERIFICAR: use a mesma config do main() do train.py
    net = PolicyNet().to(device)
    net.eval()

    # Referência: o próprio expert nas MESMAS seeds de avaliação do clone.
    base = [rollout(cfg, 90_000 + k, None, 1.0, "heuristic", device,
                    collect=False, drive_noise=0.05)[2]
            for k in range(args.eval_episodes)]
    base_win = sum(1 for i in base if i["winner"] == 0) / len(base)
    base_sd = float(np.mean([i["sdiff"] for i in base]))
    print(f"[referência] expert vs heuristic nas seeds de avaliação: "
          f"win={base_win * 100:.0f}% sdiff={base_sd:+.1f} "
          f"({args.eval_episodes} partidas)", flush=True)

    X = np.zeros((0, 41, 15, 15), np.float16)
    Y = np.zeros((0,), np.int64)
    best = (-1.0, -1e9)
    seed = 1000
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for it in range(args.iters):
        beta = 1.0 if it == 0 else 0.5 ** it
        t0 = time.time()
        for ep in range(args.episodes_per_iter):
            x, y, info = rollout(cfg, seed, None if it == 0 else net, beta,
                                 args.opponent, device, stride=args.stride)
            X, Y = np.concatenate([X, x]), np.concatenate([Y, y])
            seed += 1
            print(f"  coleta {ep + 1}/{args.episodes_per_iter}: +{len(x)} amostras "
                  f"({time.time() - t0:.0f}s) winner={info['winner']}", flush=True)
        if len(X) > args.max_samples:  # evicção aleatória para limitar a RAM
            keep = np.sort(np.random.choice(len(X), args.max_samples, replace=False))
            X, Y = X[keep], Y[keep]
        print(f"[iter {it}] beta={beta:.3f} dataset={len(X)} "
              f"coleta={time.time() - t0:.0f}s")

        fit(net, X, Y, args.epochs, args.batch_size, args.lr, device)
        last_path = str(Path(args.out).with_name(Path(args.out).stem + "_last.pt"))
        torch.save({"model": net.state_dict()}, last_path)
        print(f"  [salvo último] {last_path}", flush=True)
        win, sd = evaluate(cfg, net, device, args.eval_episodes)
        print(f"  eval vs heuristic: win={win * 100:.0f}% sdiff={sd:+.1f}")
        if (win, sd) > best:
            best = (win, sd)
            torch.save({"model": net.state_dict()}, args.out)
            print(f"  [salvo] {args.out}")

    print(f"Fim. Melhor: win={best[0] * 100:.0f}% sdiff={best[1]:+.1f}")


if __name__ == "__main__":
    main()