import numpy as np
from tankgrid import TankGridConfig, TankGridGame
from tankgrid.agents import HeuristicBot, RandomBot

cfg = TankGridConfig()


def play(seed, side):  # side=0: heurística joga de azul; side=1: de vermelho
    game = TankGridGame(cfg, seed=seed)
    game.reset(seed)
    for t in game.tanks:
        t.auto = True
    h = HeuristicBot(seed=seed, farm_until_level=6, retreat_hp=0.35, noise=0.05)
    r = RandomBot(seed=seed + 1)
    for b, s in ((h, seed), (r, seed + 1)):
        if hasattr(b, "reset"):
            b.reset(s)
    while not game.done:
        acts = {}
        for i, t in enumerate(game.tanks):
            if not t.alive:
                continue
            team = 0 if i < 3 else 1
            acts[t.id] = (h if team == side else r).act(game, t)
        game.step(acts)
    return game.winner, float(game.score[0] - game.score[1])


for side in (0, 1):
    res = [play(s, side) for s in range(10)]
    wins = sum(1 for w, _ in res if w == side)
    print(f"heurística no time {side}: vitórias {wins}/10, "
          f"sdiff médio {np.mean([d for _, d in res]):+.1f}")