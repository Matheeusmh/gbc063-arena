"""Treino PPO Multi-Agente (MAPPO/IPPO com parâmetros compartilhados) para TankGrid.

Melhorias sobre o template REINFORCE:
- Algoritmo PPO (Proximal Policy Optimization) com GAE (Generalized Advantage
  Estimation), clipping de política e valor, normalização de vantagens e
  decaimento de entropia e learning rate.
- Coleta vetorizada por passo do mundo (`TankGridGame` + `ObservationBuilder`)
  com multiprocessing no Windows/Linux, evitando a distorção de horizonte do
  passo intercalado por tanque e mantendo inferência em lote na GPU.
- Recompensa moldada por tanque e por time: placar, captura de torres, bônus
  de domínio triplo, XP, dano, abates, penalidade de morte, desvio de muros e
  potencial PBRS individual em direção às torres.
- Currículo progressivo + Liga de Self-Play: inicia contra random/idle/heuristic,
  avança para variantes do HeuristicBot e adiciona pool de checkpoints passados
  para self-play.
- Avaliação periódica determinística salvando o melhor modelo em `--out`.

Exemplos:
    python train.py --max-minutes 20
    python train.py --updates 600 --num-envs 16 --num-workers 8
    python train.py --resume checkpoints/last.pt --max-minutes 15
"""
from __future__ import annotations

import argparse
from collections import deque
import math
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from agent import Agent, N_ACTIONS, PolicyNet
from tankgrid import TankGridConfig, TankGridGame
from tankgrid.agents import HeuristicBot, IdleBot, RandomBot
from tankgrid.observations import ObservationBuilder, decode_action


# --------------------------------------------------------------------------- #
# Recompensa e utilitários do ambiente
# --------------------------------------------------------------------------- #
def _tank_tower_phi(game: TankGridGame, tank) -> float:
    """Potencial PBRS individual: -distância até a torre não-nossa mais perto."""
    targets = [t.index for t in game.towers if t.owner != 0]
    if not targets:
        return 0.0
    if not tank.alive:
        return -1.0
    d = min(int(game.dist_to_tower[k][tank.y, tank.x]) for k in targets)
    return -min(d, 40) / 40.0


def _make_opponent(mode: str, seed: int):
    if mode == "heuristic":
        return HeuristicBot(seed=seed, farm_until_level=6, retreat_hp=0.35, noise=0.05)
    if mode == "heuristic_aggro":
        return HeuristicBot(seed=seed, farm_until_level=3, retreat_hp=0.25, noise=0.02)
    if mode == "heuristic_safe":
        return HeuristicBot(seed=seed, farm_until_level=8, retreat_hp=0.45, noise=0.02)
    if mode == "random":
        return RandomBot(seed=seed)
    if mode == "idle":
        return IdleBot()
    if mode == "selfplay":
        return None
    raise ValueError(f"Modo de oponente desconhecido: {mode!r}")


_DIRS = (
    (0, 0), (1, 0), (1, -1), (0, -1),
    (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1),
)


class _EnvSlot:
    """Um jogo TankGrid com controle por passo do mundo e tracking por tanque."""

    def __init__(self, base_config: TankGridConfig, seed: int, opp_mode: str):
        self.cfg = base_config
        self.game = TankGridGame(base_config, seed=seed)
        self.builder = ObservationBuilder(self.game, view_size=15)
        self.seed = int(seed)
        self.opp_mode = opp_mode
        self.opp_bot = _make_opponent(opp_mode, seed + 10_000)
        self.prev_alive = [True, True, True]
        self.prev_xp = [0.0, 0.0, 0.0]
        self.prev_dmg = [0.0, 0.0, 0.0]
        self.prev_kills = [0, 0, 0]
        self.prev_deaths = [0, 0, 0]
        self.prev_phi = [0.0, 0.0, 0.0]
        self.reset(seed, opp_mode)

    def reset(self, seed: int, opp_mode: str):
        self.seed = int(seed)
        self.opp_mode = opp_mode
        self.game.reset(self.seed)
        for tank in self.game.tanks:
            tank.auto = True
        self.opp_bot = _make_opponent(opp_mode, self.seed + 10_000)
        if self.opp_bot is not None and hasattr(self.opp_bot, "reset"):
            self.opp_bot.reset(self.seed + 10_000)
        self._snapshot_prev()

    def _snapshot_prev(self) -> None:
        for s in range(3):
            t = self.game.tanks[s]
            self.prev_alive[s] = bool(t.alive)
            self.prev_xp[s] = float(t.xp)
            self.prev_dmg[s] = float(t.damage_dealt)
            self.prev_kills[s] = int(t.kills)
            self.prev_deaths[s] = int(t.deaths)
            self.prev_phi[s] = _tank_tower_phi(self.game, t)

    def observe(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        blue_obs = np.zeros((3, 41, 15, 15), dtype=np.float32)
        blue_alive = np.zeros((3,), dtype=bool)
        red_obs = np.zeros((3, 41, 15, 15), dtype=np.float32)
        red_alive = np.zeros((3,), dtype=bool)
        for s in range(3):
            bt = self.game.tanks[s]
            blue_alive[s] = bool(bt.alive)
            blue_obs[s] = self.builder.observe(bt.id)
            if self.opp_mode == "selfplay":
                rt = self.game.tanks[3 + s]
                red_alive[s] = bool(rt.alive)
                if rt.alive:
                    red_obs[s] = self.builder.observe(rt.id)
        return blue_obs, blue_alive, red_obs, red_alive

    def step(
        self,
        blue_acts: np.ndarray,
        red_acts: np.ndarray | None,
        next_seed: int,
        next_opp_mode: str,
    ):
        game = self.game
        actions = {}
        wall_bump = [0.0, 0.0, 0.0]

        for s in range(3):
            tank = game.tanks[s]
            if tank.alive:
                move, shoot, upg = decode_action(int(blue_acts[s]), 0)
                actions[tank.id] = (move, shoot, upg)
                if move:
                    dx, dy = _DIRS[move]
                    nx, ny = tank.x + dx, tank.y + dy
                    if not (0 <= nx < game.W and 0 <= ny < game.H) or game.solid[ny, nx]:
                        wall_bump[s] = 1.0

        for s in range(3):
            tank = game.tanks[3 + s]
            if not tank.alive:
                continue
            if self.opp_mode == "selfplay":
                actions[tank.id] = decode_action(int(red_acts[s]), 1)
            else:
                actions[tank.id] = self.opp_bot.act(game, tank)

        events = game.step(actions)
        own, opp = events[0], events[1]
        r_team = (
            0.015 * (own["score"] - opp["score"])
            + 0.40 * (own["captures"] - own["towers_lost"])
        )
        if all(tw.owner == 0 for tw in game.towers):
            r_team += 0.03
        if game.done:
            if game.winner == 0:
                r_team += 5.0
            elif game.winner == 1:
                r_team -= 5.0
            r_team += 2.0 * math.tanh((game.score[0] - game.score[1]) / 300.0)

        rewards = np.zeros((3,), dtype=np.float32)
        for s in range(3):
            tank = game.tanks[s]
            if self.prev_alive[s]:
                dxp = max(0.0, float(tank.xp) - self.prev_xp[s])
                ddmg = float(tank.damage_dealt) - self.prev_dmg[s]
                dkill = int(tank.kills) - self.prev_kills[s]
                ddeath = int(tank.deaths) - self.prev_deaths[s]
                phi_new = _tank_tower_phi(game, tank)
                dphi = (phi_new - self.prev_phi[s]) if (ddeath == 0 and tank.alive) else 0.0
                r_ind = (
                    0.04 * dxp
                    + 0.10 * ddmg
                    + 1.00 * dkill
                    - 1.50 * ddeath
                    + 0.40 * dphi
                    - 0.01 * wall_bump[s]
                )
                rewards[s] = r_team + r_ind
            else:
                rewards[s] = r_team

        done = bool(game.done)
        ep_info = None
        if done:
            summary = game.summary()
            ep_info = {
                "winner": summary["winner"],
                "score0": summary["score"][0],
                "score1": summary["score"][1],
                "steps": summary["step"],
                "kills": summary["kills"][0],
                "opp_kills": summary["kills"][1],
                "opp_mode": self.opp_mode,
            }
            self.reset(next_seed, next_opp_mode)
        else:
            self._snapshot_prev()

        return rewards, done, ep_info


# --------------------------------------------------------------------------- #
# Workers paralelos (não importam torch para spawn rápido no Windows)
# --------------------------------------------------------------------------- #
def _worker_loop(conn, base_cfg_dict: dict, n_local: int):
    cfg = TankGridConfig(**base_cfg_dict)
    slots: list[_EnvSlot] = []
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "init":
                seeds, modes = payload
                slots = [
                    _EnvSlot(cfg, int(seeds[i]), str(modes[i]))
                    for i in range(n_local)
                ]
                obs = [slot.observe() for slot in slots]
                conn.send((
                    np.stack([o[0] for o in obs]),
                    np.stack([o[1] for o in obs]),
                    np.stack([o[2] for o in obs]),
                    np.stack([o[3] for o in obs]),
                ))
            elif cmd == "step":
                b_acts, r_acts, next_seeds, next_modes = payload
                rews = np.zeros((n_local, 3), dtype=np.float32)
                dones = np.zeros((n_local,), dtype=bool)
                infos = []
                for i, slot in enumerate(slots):
                    rw, dn, info = slot.step(
                        b_acts[i],
                        None if r_acts is None else r_acts[i],
                        int(next_seeds[i]),
                        str(next_modes[i]),
                    )
                    rews[i] = rw
                    dones[i] = dn
                    if info is not None:
                        infos.append(info)
                obs = [slot.observe() for slot in slots]
                conn.send((
                    np.stack([o[0] for o in obs]),
                    np.stack([o[1] for o in obs]),
                    np.stack([o[2] for o in obs]),
                    np.stack([o[3] for o in obs]),
                    rews,
                    dones,
                    infos,
                ))
            elif cmd == "close":
                break
    finally:
        conn.close()


class VectorTankGrid:
    """Gerencia N jogos paralelos (em processos workers ou no processo local)."""

    def __init__(self, cfg: TankGridConfig, num_envs: int, num_workers: int,
                 seeds: list[int], modes: list[str]):
        self.num_envs = int(num_envs)
        self.num_workers = int(num_workers)
        self.cfg = cfg

        if self.num_workers <= 0:
            self._local = [
                _EnvSlot(cfg, int(seeds[i]), str(modes[i]))
                for i in range(self.num_envs)
            ]
            self._conns = []
            self._procs = []
        else:
            if self.num_envs % self.num_workers != 0:
                raise ValueError("--num-envs deve ser divisível por --num-workers")
            self._local = None
            self.per_worker = self.num_envs // self.num_workers
            ctx = mp.get_context("spawn")
            self._conns = []
            self._procs = []
            cfg_dict = cfg.to_dict()
            for w in range(self.num_workers):
                parent_conn, child_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_worker_loop,
                    args=(child_conn, cfg_dict, self.per_worker),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._conns.append(parent_conn)
                self._procs.append(proc)

            for w, conn in enumerate(self._conns):
                s0 = w * self.per_worker
                s1 = s0 + self.per_worker
                conn.send(("init", (seeds[s0:s1], modes[s0:s1])))

    def initial_obs(self):
        if self._local is not None:
            obs = [s.observe() for s in self._local]
            return (
                np.stack([o[0] for o in obs]),
                np.stack([o[1] for o in obs]),
                np.stack([o[2] for o in obs]),
                np.stack([o[3] for o in obs]),
            )
        res = [conn.recv() for conn in self._conns]
        return (
            np.concatenate([r[0] for r in res], axis=0),
            np.concatenate([r[1] for r in res], axis=0),
            np.concatenate([r[2] for r in res], axis=0),
            np.concatenate([r[3] for r in res], axis=0),
        )

    def step(self, b_acts: np.ndarray, r_acts: np.ndarray | None,
             next_seeds: list[int], next_modes: list[str]):
        if self._local is not None:
            rews = np.zeros((self.num_envs, 3), dtype=np.float32)
            dones = np.zeros((self.num_envs,), dtype=bool)
            infos = []
            for i, slot in enumerate(self._local):
                rw, dn, info = slot.step(
                    b_acts[i],
                    None if r_acts is None else r_acts[i],
                    int(next_seeds[i]),
                    str(next_modes[i]),
                )
                rews[i] = rw
                dones[i] = dn
                if info is not None:
                    infos.append(info)
            obs = [s.observe() for s in self._local]
            return (
                np.stack([o[0] for o in obs]),
                np.stack([o[1] for o in obs]),
                np.stack([o[2] for o in obs]),
                np.stack([o[3] for o in obs]),
                rews,
                dones,
                infos,
            )

        pw = self.per_worker
        for w, conn in enumerate(self._conns):
            s0, s1 = w * pw, (w + 1) * pw
            conn.send((
                "step",
                (
                    b_acts[s0:s1],
                    None if r_acts is None else r_acts[s0:s1],
                    next_seeds[s0:s1],
                    next_modes[s0:s1],
                ),
            ))
        res = [conn.recv() for conn in self._conns]
        infos = []
        for r in res:
            infos.extend(r[6])
        return (
            np.concatenate([r[0] for r in res], axis=0),
            np.concatenate([r[1] for r in res], axis=0),
            np.concatenate([r[2] for r in res], axis=0),
            np.concatenate([r[3] for r in res], axis=0),
            np.concatenate([r[4] for r in res], axis=0),
            np.concatenate([r[5] for r in res], axis=0),
            infos,
        )

    def close(self):
        for conn in self._conns:
            try:
                conn.send(("close", None))
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()


# --------------------------------------------------------------------------- #
# Currículo, avaliação e checkpoints
# --------------------------------------------------------------------------- #
def sample_opponent_mode(opponent_arg: str, progress: float, rng: random.Random,
                         has_pool: bool) -> str:
    if opponent_arg != "curriculum":
        if opponent_arg == "selfplay" and not has_pool:
            return "heuristic"
        return opponent_arg
    r = rng.random()
    if progress < 0.12:
        if r < 0.50:
            return "random"
        return "heuristic"
    if progress < 0.65:
        if r < 0.70:
            return "heuristic"
        if r < 0.90:
            return "heuristic_aggro"
        return "heuristic_safe"
    # Fase final: pressão forte contra heuristic + variantes + self-play com snapshots fortes
    if r < 0.60:
        return "heuristic"
    if r < 0.75:
        return "heuristic_aggro"
    if has_pool:
        return "selfplay"
    return "heuristic_safe"


@torch.inference_mode()
def evaluate_policy(
    net: PolicyNet,
    device: torch.device,
    max_steps: int = 800,
    n_heuristic: int = 10,
    n_random: int = 4,
    temperature: float = 0.50,
) -> dict[str, float]:
    """Avalia a política em lote usando a mesma amostragem estocástica do torneio."""
    net.eval()

    specs = [("heuristic", 1000 + i * 17) for i in range(n_heuristic)] + [
        ("random", 2000 + i * 17) for i in range(n_random)
    ]
    games, builders, reds, gens = [], [], [], []
    for opp_name, seed in specs:
        cfg = TankGridConfig(
            seed=seed, opponent=opp_name, max_steps=max_steps,
            control="team", auto_upgrade=True, view_size=15,
        )
        g = TankGridGame(cfg, seed=seed)
        for tank in g.tanks:
            tank.auto = True
        red = _make_opponent(opp_name, seed + 2)
        if hasattr(red, "reset"):
            red.reset(seed + 2)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 1)
        games.append(g)
        builders.append(ObservationBuilder(g, 15))
        reds.append(red)
        gens.append(gen)

    while any(not g.done for g in games):
        obs_list, refs = [], []
        for gi, g in enumerate(games):
            if g.done:
                continue
            for tank in g.tanks:
                if tank.team == 0 and tank.alive:
                    obs_list.append(builders[gi].observe(tank.id))
                    refs.append((gi, tank.id))

        actions_by_game = [{} for _ in games]
        if obs_list:
            x = torch.as_tensor(np.stack(obs_list), dtype=torch.float32, device=device)
            logits = net(x)
            probs = torch.softmax(logits / max(1e-3, temperature), dim=-1)
            for row, (gi, tid) in enumerate(refs):
                a = int(torch.multinomial(probs[row], 1, generator=gens[gi]).item())
                actions_by_game[gi][tid] = decode_action(a, 0)

        for gi, g in enumerate(games):
            if g.done:
                continue
            acts = actions_by_game[gi]
            red = reds[gi]
            for tank in g.tanks:
                if tank.team == 1 and tank.alive:
                    acts[tank.id] = red.act(g, tank)
            g.step(acts)

    def _agg(slice_games):
        wins = sum(1 for g in slice_games if g.winner == 0)
        draws = sum(1 for g in slice_games if g.winner == -1)
        sdiffs = [g.score[0] - g.score[1] for g in slice_games]
        n = max(1, len(slice_games))
        return wins / n, draws / n, float(np.mean(sdiffs))

    wh, dh, sdh = _agg(games[:n_heuristic])
    wr, _, sdr = _agg(games[n_heuristic:])
    net.train()
    return {
        "win_heur": wh,
        "draw_heur": dh,
        "sdiff_heur": sdh,
        "win_rand": wr,
        "sdiff_rand": sdr,
    }


def save_policy_checkpoint(path: str | Path, net: nn.Module, update: int,
                           config: TankGridConfig) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "obs_shape": (41, 15, 15),
        "n_actions": N_ACTIONS,
        "update": int(update),
        "algorithm": "ppo",
        "config": config.to_dict(),
    }
    torch.save(payload, target)


def save_full_checkpoint(
    path: str | Path,
    net: nn.Module,
    optimizer: torch.optim.Optimizer,
    update: int,
    total_steps: int,
    best_metric: tuple[float, float],
    config: TankGridConfig,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "update": int(update),
        "total_steps": int(total_steps),
        "best_metric": best_metric,
        "algorithm": "ppo",
        "config": config.to_dict(),
    }, target)


# --------------------------------------------------------------------------- #
# Parsing e loop principal PPO
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--updates", type=int, default=600,
                        help="Número máximo de atualizações PPO")
    parser.add_argument("--max-minutes", type=float, default=0.0,
                        help="Limite de tempo em minutos (0 = usa --updates)")
    parser.add_argument("--num-envs", type=int, default=16,
                        help="Jogos paralelos por rollout")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Processos workers (0 = processo único)")
    parser.add_argument("--rollout-steps", type=int, default=128,
                        help="Passos do mundo por atualização")
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-final", type=float, default=5e-5)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-start", type=float, default=0.008)
    parser.add_argument("--ent-end", type=float, default=0.0015)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--opponent",
                        choices=("curriculum", "heuristic", "heuristic_aggro",
                                 "random", "idle", "selfplay"),
                        default="curriculum")
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda ou cuda:0")
    parser.add_argument("--out", default="checkpoints/policy.pt",
                        help="Caminho final do melhor modelo para submissão")
    parser.add_argument("--last-out", default="checkpoints/last.pt",
                        help="Checkpoint completo para retomar treino")
    parser.add_argument("--resume", default="",
                        help="Checkpoint completo para retomar (--last-out)")
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--pool-every", type=int, default=20,
                        help="Frequência de snapshots para self-play")
    parser.add_argument("--pool-size", type=int, default=6)
    return parser.parse_args(argv)


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    py_rng = random.Random(args.seed)

    cfg = TankGridConfig(
        seed=args.seed,
        opponent="heuristic",
        max_steps=args.max_steps,
        control="team",
        auto_upgrade=True,
        view_size=15,
    )

    net = PolicyNet(N_ACTIONS).to(device)
    opp_net = PolicyNet(N_ACTIONS).to(device)
    opp_net.eval()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)

    start_update = 1
    total_steps = 0
    best_metric = (-1.0, -1e9)  # (win_heur, score_diff_heur)
    pool: deque[dict[str, torch.Tensor]] = deque(maxlen=args.pool_size)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_update = int(ckpt.get("update", 0)) + 1
        total_steps = int(ckpt.get("total_steps", 0))
        best_metric = tuple(ckpt.get("best_metric", best_metric))
        print(f"Retomando de {args.resume} (update={start_update - 1}, "
              f"best={best_metric})")

    pool.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})

    seed_counter = args.seed + 100 + start_update * 37
    init_seeds = []
    init_modes = []
    for _ in range(args.num_envs):
        seed_counter += 1
        init_seeds.append(seed_counter)
        init_modes.append(sample_opponent_mode(args.opponent, 0.0, py_rng, False))

    vec = VectorTankGrid(cfg, args.num_envs, args.num_workers, init_seeds, init_modes)
    b_obs, b_alive, r_obs, r_alive = vec.initial_obs()

    n_params = sum(p.numel() for p in net.parameters())
    print(f"PPO TankGrid | device={device} | params={n_params:,} | "
          f"envs={args.num_envs} (workers={args.num_workers}) | "
          f"rollout={args.rollout_steps} | opp={args.opponent}")
    if args.max_minutes > 0:
        print(f"Orçamento: {args.max_minutes:.1f} min (ou até {args.updates} updates)")
    else:
        print(f"Orçamento: {args.updates} updates")

    started = time.time()
    recent_eps: deque[dict] = deque(maxlen=60)
    saved_out_once = bool(args.resume) and Path(args.out).exists()

    # Rastreamento contínuo de recompensas acumuladas enquanto um tanque está morto.
    # Cada stream (env, slot) guarda o último registro ativo para atribuir recompensa
    # de time ou fim de episódio ocorrida durante o respawn.
    pending_dead_rew = np.zeros((args.num_envs, 3), dtype=np.float32)
    pending_dead_done = np.zeros((args.num_envs, 3), dtype=bool)
    dead_gap = np.ones((args.num_envs, 3), dtype=np.int32)

    # Buffers pré-alocados uma única vez para evitar fragmentação de RAM no Windows.
    max_samples = args.num_envs * 3 * args.rollout_steps
    buf_obs = np.empty((max_samples, 41, 15, 15), dtype=np.float32)
    buf_acts = np.empty((max_samples,), dtype=np.int64)
    buf_logps = np.empty((max_samples,), dtype=np.float32)
    buf_vals = np.empty((max_samples,), dtype=np.float32)
    buf_rews = np.empty((max_samples,), dtype=np.float32)
    buf_dones = np.empty((max_samples,), dtype=bool)
    buf_gaps = np.empty((max_samples,), dtype=np.int32)
    buf_rets = np.empty((max_samples,), dtype=np.float32)
    buf_advs = np.empty((max_samples,), dtype=np.float32)

    try:
        for update in range(start_update, args.updates + 1):
            elapsed_min = (time.time() - started) / 60.0
            if args.max_minutes > 0:
                progress = min(1.0, elapsed_min / args.max_minutes)
            else:
                progress = min(1.0, (update - 1) / max(1, args.updates))
            if args.resume:
                progress = max(0.35, progress)

            lr_now = args.lr + 0.5 * (args.lr_final - args.lr) * (
                1.0 - math.cos(math.pi * progress)
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            eff_ent_start = 0.004 if args.resume else args.ent_start
            ent_coef = eff_ent_start + (args.ent_end - eff_ent_start) * progress

            # Escolhe um snapshot da liga para o bloco de rollout atual.
            opp_net.load_state_dict(pool[py_rng.randrange(len(pool))])

            # Armazena apenas os índices no buffer fixo por stream (env, slot).
            stream_idx: list[list[int]] = [[] for _ in range(args.num_envs * 3)]
            cursor = 0

            net.eval()
            for _step in range(args.rollout_steps):
                # Inferência em lote para todos os tanques azuis vivos.
                b_acts = np.zeros((args.num_envs, 3), dtype=np.int64)
                active_idx = np.flatnonzero(b_alive.reshape(-1))
                step_logp = np.zeros((args.num_envs, 3), dtype=np.float32)
                step_val = np.zeros((args.num_envs, 3), dtype=np.float32)

                if len(active_idx) > 0:
                    obs_flat = b_obs.reshape(-1, 41, 15, 15)[active_idx]
                    with torch.no_grad():
                        x = torch.as_tensor(obs_flat, dtype=torch.float32, device=device)
                        logits, vals = net.forward_ac(x)
                        dist = torch.distributions.Categorical(logits=logits)
                        acts = dist.sample()
                        logps = dist.log_prob(acts)
                    b_acts.reshape(-1)[active_idx] = acts.cpu().numpy()
                    step_logp.reshape(-1)[active_idx] = logps.cpu().numpy()
                    step_val.reshape(-1)[active_idx] = vals.cpu().numpy()

                # Inferência para tanques vermelhos em envs de self-play.
                r_active_idx = np.flatnonzero(r_alive.reshape(-1))
                r_acts = None
                if len(r_active_idx) > 0:
                    r_acts = np.zeros((args.num_envs, 3), dtype=np.int64)
                    r_obs_flat = r_obs.reshape(-1, 41, 15, 15)[r_active_idx]
                    with torch.no_grad():
                        rx = torch.as_tensor(r_obs_flat, dtype=torch.float32, device=device)
                        r_logits = opp_net(rx)
                        r_probs = torch.softmax(r_logits / 0.80, dim=-1)
                        r_sampled = torch.multinomial(r_probs, 1).squeeze(-1)
                    r_acts.reshape(-1)[r_active_idx] = r_sampled.cpu().numpy()

                next_seeds = []
                next_modes = []
                for _ in range(args.num_envs):
                    seed_counter += 1
                    next_seeds.append(seed_counter)
                    next_modes.append(
                        sample_opponent_mode(
                            args.opponent, progress, py_rng, len(pool) > 1
                        )
                    )

                nb_obs, nb_alive, nr_obs, nr_alive, rews, dones, ep_infos = vec.step(
                    b_acts, r_acts, next_seeds, next_modes
                )
                recent_eps.extend(ep_infos)
                total_steps += int(len(active_idx))

                # Registra transições in-place no buffer pré-alocado.
                for e in range(args.num_envs):
                    done_e = bool(dones[e])
                    for s in range(3):
                        sid = e * 3 + s
                        s_list = stream_idx[sid]
                        if b_alive[e, s]:
                            if s_list:
                                prev_i = s_list[-1]
                                if pending_dead_rew[e, s] != 0.0:
                                    buf_rews[prev_i] += float(pending_dead_rew[e, s])
                                if pending_dead_done[e, s]:
                                    buf_dones[prev_i] = True
                                if not buf_dones[prev_i]:
                                    buf_gaps[prev_i] = int(dead_gap[e, s])
                            pending_dead_rew[e, s] = 0.0
                            pending_dead_done[e, s] = False
                            dead_gap[e, s] = 1

                            buf_obs[cursor] = b_obs[e, s]
                            buf_acts[cursor] = int(b_acts[e, s])
                            buf_logps[cursor] = float(step_logp[e, s])
                            buf_vals[cursor] = float(step_val[e, s])
                            buf_rews[cursor] = float(rews[e, s])
                            buf_dones[cursor] = done_e
                            buf_gaps[cursor] = 1
                            s_list.append(cursor)
                            cursor += 1
                        else:
                            pending_dead_rew[e, s] += float(rews[e, s])
                            if done_e:
                                pending_dead_done[e, s] = True
                                dead_gap[e, s] = 1
                            else:
                                dead_gap[e, s] += 1

                        if done_e and s_list:
                            buf_dones[s_list[-1]] = True
                            pending_dead_rew[e, s] = 0.0
                            pending_dead_done[e, s] = False
                            dead_gap[e, s] = 1

                b_obs, b_alive, r_obs, r_alive = nb_obs, nb_alive, nr_obs, nr_alive

            # Bootstrap final para GAE em todos os streams (env, slot).
            with torch.no_grad():
                x_last = torch.as_tensor(
                    b_obs.reshape(-1, 41, 15, 15), dtype=torch.float32, device=device
                )
                _, last_vals = net.forward_ac(x_last)
                last_vals_np = last_vals.cpu().numpy().reshape(args.num_envs, 3)

            for e in range(args.num_envs):
                for s in range(3):
                    s_list = stream_idx[e * 3 + s]
                    if not s_list:
                        continue
                    last_i = s_list[-1]
                    if pending_dead_rew[e, s] != 0.0:
                        buf_rews[last_i] += float(pending_dead_rew[e, s])
                        pending_dead_rew[e, s] = 0.0
                    if pending_dead_done[e, s]:
                        buf_dones[last_i] = True
                        pending_dead_done[e, s] = False

                    gae = 0.0
                    next_v = float(last_vals_np[e, s])
                    for idx_pos in reversed(s_list):
                        nt = 0.0 if buf_dones[idx_pos] else 1.0
                        g = args.gamma ** int(buf_gaps[idx_pos])
                        delta = buf_rews[idx_pos] + g * nt * next_v - buf_vals[idx_pos]
                        gae = delta + g * args.gae_lambda * nt * gae
                        buf_advs[idx_pos] = gae
                        buf_rets[idx_pos] = gae + buf_vals[idx_pos]
                        next_v = float(buf_vals[idx_pos])

            n_samples = cursor
            adv_slice = buf_advs[:n_samples]
            adv_mean = float(adv_slice.mean())
            adv_std = float(adv_slice.std()) + 1e-8
            adv_slice[:] = (adv_slice - adv_mean) / adv_std

            # Tensores 1D leves na GPU; observações vão por minibatch (18 MB) para evitar picos de RAM.
            b_acts_t = torch.as_tensor(buf_acts[:n_samples], dtype=torch.int64, device=device)
            b_logps_t = torch.as_tensor(buf_logps[:n_samples], dtype=torch.float32, device=device)
            b_rets_t = torch.as_tensor(buf_rets[:n_samples], dtype=torch.float32, device=device)
            b_advs_t = torch.as_tensor(adv_slice, dtype=torch.float32, device=device)
            b_vals_t = torch.as_tensor(buf_vals[:n_samples], dtype=torch.float32, device=device)

            # Atualização PPO com minibatches embaralhados.
            net.train()
            mb_size = min(args.minibatch_size, n_samples)
            pg_losses, vf_losses, ent_vals, approx_kls = [], [], [], []

            for _epoch in range(args.ppo_epochs):
                perm_np = np.random.permutation(n_samples)
                for start in range(0, n_samples, mb_size):
                    idx_np = perm_np[start:start + mb_size]
                    idx_t = torch.as_tensor(idx_np, dtype=torch.int64, device=device)
                    mb_obs = torch.as_tensor(buf_obs[idx_np], dtype=torch.float32, device=device)
                    logits, new_val = net.forward_ac(mb_obs)
                    dist = torch.distributions.Categorical(logits=logits)
                    new_logp = dist.log_prob(b_acts_t[idx_t])
                    entropy = dist.entropy().mean()

                    log_ratio = new_logp - b_logps_t[idx_t]
                    ratio = log_ratio.exp()

                    mb_adv = b_advs_t[idx_t]
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.maximum(pg1, pg2).mean()

                    # Value clipping para estabilizar o crítico.
                    v_clipped = b_vals_t[idx_t] + torch.clamp(
                        new_val - b_vals_t[idx_t], -args.clip_coef, args.clip_coef
                    )
                    vf_loss = 0.5 * torch.maximum(
                        (new_val - b_rets_t[idx_t]) ** 2,
                        (v_clipped - b_rets_t[idx_t]) ** 2,
                    ).mean()

                    loss = pg_loss + args.vf_coef * vf_loss - ent_coef * entropy

                    optimizer.zero_grad()
                    loss.backward()
                    if args.grad_clip > 0:
                        nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
                    optimizer.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    pg_losses.append(float(pg_loss.detach()))
                    vf_losses.append(float(vf_loss.detach()))
                    ent_vals.append(float(entropy.detach()))
                    approx_kls.append(approx_kl)

            if update % args.pool_every == 0 and progress >= 0.45:
                pool.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})

            # Log de treino
            if recent_eps:
                win_rate = 100.0 * sum(1 for e in recent_eps if e["winner"] == 0) / len(recent_eps)
                avg_sdiff = float(np.mean([e["score0"] - e["score1"] for e in recent_eps]))
                avg_kills = float(np.mean([e["kills"] for e in recent_eps]))
            else:
                win_rate, avg_sdiff, avg_kills = 0.0, 0.0, 0.0

            sps = total_steps / max(1e-6, time.time() - started)
            if update == 1 or update % 5 == 0:
                print(
                    f"upd {update:4d} ({progress*100:5.1f}%) | "
                    f"steps {total_steps:7d} ({sps:5.0f}/s) | "
                    f"win60 {win_rate:5.1f}% | sdiff {avg_sdiff:+6.1f} | "
                    f"kills {avg_kills:4.1f} | "
                    f"pg {np.mean(pg_losses):+.4f} vf {np.mean(vf_losses):.3f} "
                    f"ent {np.mean(ent_vals):.3f} kl {np.mean(approx_kls):.4f}"
                )

            # Avaliação determinística periódica & salvamento do melhor modelo
            if args.eval_every > 0 and update % args.eval_every == 0:
                ev = evaluate_policy(net, device, max_steps=args.max_steps)
                metric = (ev["win_heur"], ev["sdiff_heur"])
                tag = ""
                if metric > best_metric or not saved_out_once:
                    best_metric = metric
                    save_policy_checkpoint(args.out, net, update, cfg)
                    saved_out_once = True
                    tag = " [NOVO MELHOR -> salvo]"
                print(
                    f"  [EVAL upd {update:4d}] vs heuristic: "
                    f"win={ev['win_heur']*100:5.1f}% draw={ev['draw_heur']*100:4.1f}% "
                    f"sdiff={ev['sdiff_heur']:+6.1f} | "
                    f"vs random: win={ev['win_rand']*100:5.1f}% "
                    f"sdiff={ev['sdiff_rand']:+6.1f}{tag}"
                )

            if args.save_every > 0 and update % args.save_every == 0:
                save_full_checkpoint(
                    args.last_out, net, optimizer, update, total_steps, best_metric, cfg
                )
                if not saved_out_once:
                    save_policy_checkpoint(args.out, net, update, cfg)
                    saved_out_once = True

            if args.max_minutes > 0 and (time.time() - started) / 60.0 >= args.max_minutes:
                print(f"Limite de {args.max_minutes:g} min atingido no update {update}.")
                break
    finally:
        vec.close()
        last_upd = locals().get("update", start_update - 1)
        save_full_checkpoint(
            args.last_out, net, optimizer, last_upd, total_steps, best_metric, cfg
        )
        if not saved_out_once:
            save_policy_checkpoint(args.out, net, last_upd, cfg)

    elapsed = (time.time() - started) / 60.0
    print(
        f"Treino concluído em {elapsed:.2f} min | steps={total_steps:,} | "
        f"melhor heuristic win={best_metric[0]*100:.1f}% sdiff={best_metric[1]:+.1f}"
    )
    print(f"Melhor modelo salvo em: {args.out}")
    print(f"Para assistir: python play.py --weights {args.out}")


if __name__ == "__main__":
    main()
