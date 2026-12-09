"""Avaliador LOCAL. Só os bots oficiais recebem game; políticas recebem obs.
O isolamento de segurança completo pertence ao avaliador oficial.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np

from tankgrid import TankGridConfig, TankGridGame
from tankgrid.agents import make_bot
from tankgrid.observations import ObservationBuilder, decode_action
from tankgrid.replay import Recorder


def valid_action(action):
    if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
        raise TypeError(f"Agent.act deve devolver inteiro; recebeu {type(action).__name__}")
    action = int(action)
    if not 0 <= action <= 80:
        raise ValueError(f"Ação inválida: {action}")
    return action


def _worker(pipe, folder, weights):
    """Processo local para evitar conflito entre os dois módulos agent.py."""
    try:
        sys.path.insert(0, folder)
        import torch
        torch.set_num_threads(1)
        spec = importlib.util.spec_from_file_location("candidate_agent", str(Path(folder) / "agent.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        agent = module.Agent(weights_path=weights, device="cpu")
        pipe.send((True, "loaded"))
        while True:
            operation, data = pipe.recv()
            if operation == "close":
                break
            if operation == "reset":
                if hasattr(agent, "reset"):
                    agent.reset(data)
                pipe.send((True, None))
            elif operation == "act":
                pipe.send((True, valid_action(agent.act(data))))
    except EOFError:
        pass
    except BaseException as exc:
        try:
            pipe.send((False, f"{type(exc).__name__}: {exc}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        pipe.close()


class ProcessPolicy:
    """Separa importações e aplica timeout local, sem fingir um sandbox oficial."""
    def __init__(self, folder, weights, action_timeout=2.0, load_timeout=90.0):
        folder, weights = Path(folder).resolve(), Path(weights).resolve()
        if not (folder / "agent.py").is_file():
            raise FileNotFoundError(f"Não existe: {folder / 'agent.py'}")
        if not weights.is_file():
            raise FileNotFoundError(f"Pesos ausentes: {weights}. Treine ou peça o arquivo ao autor.")
        self.folder, self.weights = str(folder), str(weights)
        self.timeout = action_timeout
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_worker, args=(child, str(folder), str(weights)), daemon=True)
        self.process.start()
        child.close()
        try:
            self._receive(load_timeout)
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout):
        if not self.pipe.poll(timeout):
            raise TimeoutError(f"Agente excedeu o timeout LOCAL de {timeout:g}s.")
        ok, data = self.pipe.recv()
        if not ok:
            raise RuntimeError(data)
        return data

    def reset(self, seed):
        self.pipe.send(("reset", int(seed)))
        self._receive(self.timeout)

    def act(self, obs):
        self.pipe.send(("act", obs))
        return self._receive(self.timeout)

    def close(self):
        if self.process.is_alive():
            try:
                self.pipe.send(("close", None))
            except (OSError, BrokenPipeError):
                pass
            self.process.join(2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(2)
        self.pipe.close()


def play_match(policy_a, opponent, seed, side_a=0, max_steps=800,
               replay=None, match_timeout=300.0):
    """Uma partida; opponent é nome oficial ou uma política act(obs)."""
    cfg = TankGridConfig(seed=seed, max_steps=max_steps, control="team", auto_upgrade=True)
    game = TankGridGame(cfg, seed=seed)
    for tank in game.tanks:
        tank.auto = True
    builder = ObservationBuilder(game, 15)
    reference = make_bot(opponent, seed=seed + 20000) if isinstance(opponent, str) else None
    policies = {side_a: policy_a, 1 - side_a: opponent}
    recorder = Recorder(game) if replay else None
    policy_a.reset(seed + 10000)
    if reference is not None:
        reference.reset(seed + 20000)
    else:
        opponent.reset(seed + 20000)
    peak = [0.0, 0.0]
    start = time.perf_counter()
    while not game.done:
        if time.perf_counter() - start > match_timeout:
            raise TimeoutError("Partida excedeu o timeout LOCAL; não é o limite oficial do torneio.")
        actions = {}
        for tank in game.tanks:
            if not tank.alive:
                continue
            if tank.team != side_a and reference is not None:
                actions[tank.id] = reference.act(game, tank)
            else:
                obs = builder.observe(tank.id)
                before = time.perf_counter()
                action = valid_action(policies[tank.team].act(obs))
                peak[tank.team] = max(peak[tank.team], time.perf_counter() - before)
                actions[tank.id] = decode_action(action, tank.team)
        game.step(actions)
    if recorder:
        recorder.save(replay)
    score_a, score_b = int(game.score[side_a]), int(game.score[1 - side_a])
    return {
        "seed": seed, "side_a": "azul" if side_a == 0 else "vermelho",
        "result_a": "empate" if game.winner == -1 else "vitoria" if game.winner == side_a else "derrota",
        "score_a": score_a, "score_b": score_b, "margin_a": score_a - score_b,
        "world_steps": game.step_count, "reason": game.win_reason,
        "seconds": round(time.perf_counter() - start, 3),
        "max_action_ms_a": round(1000 * peak[side_a], 3),
        "max_action_ms_b": round(1000 * peak[1 - side_a], 3),
        "replay": str(replay) if replay else None,
    }


def summarize(rows):
    n = len(rows)
    wins = sum(r["result_a"] == "vitoria" for r in rows)
    draws = sum(r["result_a"] == "empate" for r in rows)
    return {"matches": n, "wins": wins, "draws": draws, "losses": n - wins - draws,
            "win_rate": wins / n if n else 0.0,
            "points_per_match": (3 * wins + draws) / n if n else 0.0,
            "mean_margin": sum(r["margin_a"] for r in rows) / n if n else 0.0}


def series(policy_a, opponent, seed_start, seeds, both_sides=True,
           max_steps=800, replay_dir=None, match_timeout=300.0, verbose=True):
    rows = []
    for seed in range(seed_start, seed_start + seeds):
        for side in ((0, 1) if both_sides else (0,)):
            replay = Path(replay_dir) / f"seed{seed}_a{'azul' if side == 0 else 'vermelho'}.npz" if replay_dir else None
            row = play_match(policy_a, opponent, seed, side, max_steps, replay, match_timeout)
            rows.append(row)
            if verbose:
                print(f"seed={seed} A={row['side_a']} {row['result_a']} "
                      f"placar={row['score_a']}-{row['score_b']} passos={row['world_steps']}", flush=True)
    return rows


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
