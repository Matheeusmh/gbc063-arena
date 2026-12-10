import numpy as np
from tankgrid import TankGridConfig, TankGridGame
from tankgrid.agents import HeuristicBot
from tankgrid.observations import ObservationBuilder, decode_action

cfg = TankGridConfig()


def make(seed, noise):
    b = HeuristicBot(seed=seed, farm_until_level=6, retreat_hp=0.35, noise=noise)
    if hasattr(b, "reset"):
        b.reset(seed)
    return b


def play(seed, use_obs):
    game = TankGridGame(cfg, seed=seed)
    builder = ObservationBuilder(game, view_size=15) if use_obs else None
    game.reset(seed)
    for t in game.tanks:
        t.auto = True
    blue = make(seed + 1, 0.0)
    red = make(seed + 10_000, 0.05)
    steps = 0
    while not game.done:
        acts = {}
        blue_alive = [t for t in game.tanks[:3] if t.alive]
        if use_obs:
            for t in blue_alive:
                builder.observe(t.id)
        for t in blue_alive:
            mv, sh, _ = blue.act(game, t)
            acts[t.id] = decode_action(int(mv) * 9 + int(sh), 0)
        for t in game.tanks[3:]:
            if t.alive:
                acts[t.id] = red.act(game, t)
        game.step(acts)
        steps += 1
    return game.winner, float(game.score[0] - game.score[1]), steps


for label, use_obs, seeds in (
    ("sem observe, seeds 0-9      ", False, range(10)),
    ("com observe, seeds 0-9      ", True, range(10)),
    ("sem observe, seeds 1000-1009", False, range(1000, 1010)),
    ("com observe, seeds 1000-1009", True, range(1000, 1010)),
):
    res = [play(s, use_obs) for s in seeds]
    w = sum(1 for x, _, _ in res if x == 0)
    print(f"{label}: vit {w}/10 | sdiff {np.mean([d for _, d, _ in res]):+.1f} "
          f"| passos médios {np.mean([n for _, _, n in res]):.0f}")