"""Simula a avaliação do professor sobre o gbc063_submission.zip.

- extrai o zip numa pasta temporária limpa (sem checkpoints/, sem train.py);
- importa o agent.py de lá e confere que ele não depende do projeto;
- força CPU e 1 thread (o torneio roda em CPU, com limites);
- confere o contrato (tipo/faixa da ação, reset com seed, determinismo);
- mede o tempo por ação;
- joga partidas usando o mesmo adaptador do torneio (PolicyBot) contra o heuristic.

Uso (dentro de arena-matheus/):
    python test_submissao.py gbc063_submission.zip 6
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # o torneio roda em CPU

import re
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

zip_path = Path(sys.argv[1] if len(sys.argv) > 1 else "gbc063_submission.zip").resolve()
n_games = int(sys.argv[2]) if len(sys.argv) > 2 else 6

failures = []


def check(name, cond, detail=""):
    print(f"[{'OK' if cond else 'FALHOU'}] {name}" + (f" - {detail}" if detail else ""))
    if not cond:
        failures.append(name)


tmp = Path(tempfile.mkdtemp(prefix="submissao_"))
try:
    # 1) Conteúdo do zip -------------------------------------------------------
    check("zip existe", zip_path.exists(), str(zip_path))
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        z.extractall(tmp)
    print("conteúdo do zip:", names)
    for req in ("agent.py", "policy.pt", "equipe.json"):
        check(f"zip contém {req}", req in names)
    proibidos = [n for n in names if n.startswith(("tankgrid", ".venv", "checkpoints",
                                                   "train.py", "play.py", "submit.py"))]
    check("zip sem arquivos proibidos", not proibidos, str(proibidos))

    # 2) Imports do agent.py ---------------------------------------------------
    src = (tmp / "agent.py").read_text(encoding="utf-8")
    mods = sorted({m.split(".")[0] for m in
                   re.findall(r"^\s*(?:from|import)\s+([\w\.]+)", src, re.M)})
    print("módulos importados pelo agent.py:", mods)
    ruins = {"tankgrid", "subprocess", "socket", "urllib", "requests", "http",
             "shutil", "multiprocessing", "ctypes"} & set(mods)
    check("agent.py sem imports proibidos", not ruins, str(sorted(ruins)))
    if re.search(r"\bopen\s*\(", src):
        print("[AVISO] agent.py usa open(...); confira que não lê fora da pasta")

    # 3) Importa o agente SÓ da pasta extraída ---------------------------------
    sys.path.insert(0, str(tmp))
    sys.modules.pop("agent", None)
    import agent as ag
    import torch

    torch.set_num_threads(1)
    check("agent importado da pasta extraída",
          Path(ag.__file__).resolve().parent == tmp.resolve(), ag.__file__)
    check("agent não importou tankgrid", "tankgrid" not in sys.modules)

    agent = ag.Agent(str(tmp / "policy.pt"), device="cpu")
    check("pesos carregados do weights_path", True)

    # 4) Contrato, tempo e determinismo ----------------------------------------
    rng = np.random.default_rng(0)
    bad, times = [], []
    agent.reset(0)
    for _ in range(200):
        obs = rng.uniform(-1, 1, size=(41, 15, 15)).astype(np.float32)
        t0 = time.perf_counter()
        a = agent.act(obs)
        times.append(time.perf_counter() - t0)
        if isinstance(a, bool) or not isinstance(a, int) or not 0 <= a <= 80:
            bad.append(a)
    check("act devolve int em 0..80", not bad, str(bad[:5]))
    print(f"      tempo por ação (CPU, 1 thread): média {np.mean(times) * 1000:.1f} ms | "
          f"máx {np.max(times) * 1000:.1f} ms")

    fixed = rng.uniform(-1, 1, size=(41, 15, 15)).astype(np.float32)
    agent.reset(123)
    s1 = [agent.act(fixed) for _ in range(30)]
    agent.reset(123)
    s2 = [agent.act(fixed) for _ in range(30)]
    check("reset(seed) reproduz as mesmas ações", s1 == s2)

    # 5) Partidas com o adaptador do torneio -----------------------------------
    from tankgrid import TankGridConfig, TankGridGame
    from tankgrid.agents import HeuristicBot, PolicyBot

    game_times, bad_game = [], []
    orig_act = agent.act

    def timed(obs, *a, **k):
        t0 = time.perf_counter()
        r = orig_act(obs, *a, **k)
        game_times.append(time.perf_counter() - t0)
        if isinstance(r, bool) or not isinstance(r, int) or not 0 <= r <= 80:
            bad_game.append(r)
        return r

    agent.act = timed
    wins = 0
    for i in range(n_games):
        seed = 7000 + i * 13
        try:
            cfg = TankGridConfig(seed=seed, opponent="heuristic", max_steps=800,
                                 control="team", auto_upgrade=True, view_size=15)
            g = TankGridGame(cfg, seed=seed)
            for t in g.tanks:
                t.auto = True
            blue = PolicyBot(agent)
            blue.reset(seed)
            red = HeuristicBot(seed=seed + 2, farm_until_level=6,
                               retreat_hp=0.35, noise=0.05)
            red.reset(seed + 2)
            while not g.done:
                acts = {}
                for t in g.tanks:
                    if t.alive:
                        acts[t.id] = (blue if t.team == 0 else red).act(g, t)
                g.step(acts)
            wins += int(g.winner == 0)
            print(f"  partida {i + 1}/{n_games} seed {seed}: winner={g.winner} "
                  f"passos={g.step_count} placar={g.score[0]}x{g.score[1]}", flush=True)
        except Exception:
            traceback.print_exc()
            failures.append(f"exceção na partida {i + 1}")
    check("ações das partidas válidas", not bad_game, str(bad_game[:5]))
    if game_times:
        print(f"      tempo por ação nas partidas: média {np.mean(game_times) * 1000:.1f} ms "
              f"| máx {np.max(game_times) * 1000:.1f} ms | total {len(game_times)} ações")
    print(f"      vitórias contra heuristic: {wins}/{n_games}")

finally:
    shutil.rmtree(tmp, ignore_errors=True)

print()
if failures:
    print("RESULTADO: FALHOU ->", failures)
    sys.exit(1)
print("RESULTADO: tudo certo na simulação.")