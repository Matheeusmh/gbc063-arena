import numpy as np
from tankgrid import TankGridConfig, TankGridGame
from tankgrid.agents import HeuristicBot
from tankgrid.observations import decode_action

cfg = TankGridConfig()


def make(seed, noise):
    b = HeuristicBot(seed=seed, farm_until_level=6, retreat_hp=0.35, noise=noise)
    if hasattr(b, "reset"):
        b.reset(seed)
    return b


def play(seed, blue_noise, roundtrip):
    game = TankGridGame(cfg, seed=seed)
    game.reset(seed)
    for t in game.tanks:
        t.auto = True
    blue = make(seed + 1, blue_noise)
    red = make(seed + 10_000, 0.05)
    while not game.done:
        acts = {}
        for i, t in enumerate(game.tanks):
            if not t.alive:
                continue
            if i < 3:
                mv, sh, upg = blue.act(game, t)
                if roundtrip:
                    acts[t.id] = decode_action(int(mv) * 9 + int(sh), 0)
                else:
                    acts[t.id] = (mv, sh, upg)
            else:
                acts[t.id] = red.act(game, t)
        game.step(acts)
    return game.winner, float(game.score[0] - game.score[1])


for noise, rt in ((0.05, False), (0.0, False), (0.05, True), (0.0, True)):
    res = [play(s, noise, rt) for s in range(10)]
    w = sum(1 for x, _ in res if x == 0)
    l = sum(1 for x, _ in res if x == 1)
    print(f"azul noise={noise} roundtrip={rt}: "
          f"vit {w} | derr {l} | emp {10 - w - l} | "
          f"sdiff {np.mean([d for _, d in res]):+.1f}")