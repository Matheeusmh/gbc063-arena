"""Treinamento PPO + GAE, com CNN, retomada e validação em seeds separadas.
Ex.: python train.py --opponent random --max-minutes 60 --out checkpoints/random
A recompensa e o motor do professor são preservados.
"""
from __future__ import annotations
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from agent import PolicyNet, ARCHITECTURE
from tankgrid import TankGridConfig
from tankgrid.env import TankGridEnv
from tools.matches import series, summarize


def calculate_gae(rewards, values, next_values, terminated, episode_ends, gamma, lam):
    """Bootstrap em corte de rollout/truncamento; sem bootstrap em terminal.
    Não mistura vantagens de episódios diferentes. Cada índice é env.step,
    ou seja, decisão de UM tanque, não um passo completo do mundo.
    """
    advantages = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        running = delta + gamma * lam * (1.0 - episode_ends[t]) * running
        advantages[t] = running
    return advantages, advantages + np.asarray(values, dtype=np.float32)


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    for i in range(15):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if i == 14: raise
            time.sleep(0.2)


def append_csv(path, row):
    path = Path(path)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists: w.writeheader()
        w.writerow(row)


class ValidationPolicy:
    """Usa a rede atual com RNG próprio: avaliação não consome RNG do treino."""
    def __init__(self, net, device):
        self.net, self.device = net, device
        self.generator = torch.Generator(device=device)
    def reset(self, seed):
        self.generator.manual_seed(seed)
    @torch.inference_mode()
    def act(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = torch.softmax(self.net(x).squeeze(0), -1)
        return int(torch.multinomial(probs, 1, generator=self.generator).item())


def ppo_update(net, optimizer, observations, actions, log_probs, advantages, returns, args, device):
    x = torch.as_tensor(np.stack(observations), device=device)
    actions = torch.as_tensor(actions, dtype=torch.long, device=device)
    old_log = torch.as_tensor(log_probs, dtype=torch.float32, device=device)
    adv = torch.as_tensor(advantages, device=device)
    ret = torch.as_tensor(returns, device=device)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    stats = []
    stop = False
    for _ in range(args.epochs):
        order = torch.randperm(len(x), device=device)
        for ids in order.split(args.batch_size):
            logits, value = net.actor_critic(x[ids])
            distribution = torch.distributions.Categorical(logits=logits)
            log_ratio = distribution.log_prob(actions[ids]) - old_log[ids]
            ratio = log_ratio.exp()
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            if args.target_kl > 0 and float(approx_kl.detach()) > args.target_kl:
                stop = True
                break
            policy_loss = -torch.minimum(ratio * adv[ids],
                ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * adv[ids]).mean()
            value_loss = 0.5 * (ret[ids] - value).square().mean()
            entropy = distribution.entropy().mean()
            loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Loss não finita. Último checkpoint válido foi preservado.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            stats.append([float(z.detach()) for z in (policy_loss, value_loss, entropy, approx_kl)])
        if stop: break
    means = np.mean(stats, axis=0) if stats else np.zeros(4)
    return dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl"), map(float, means)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=200, help="episódios adicionais nesta execução")
    p.add_argument("--max-minutes", type=float, default=60.0, help="0 = sem limite; validação pode ultrapassar")
    p.add_argument("--max-updates", type=int, default=0, help="limite adicional de updates; 0 = sem limite")
    p.add_argument("--opponent", choices=("random", "heuristic", "idle"), default="random")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--rollout", type=int, default=512)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--grad-clip", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--eval-every", type=int, default=20, help="updates entre avaliações; 0 desliga inclusive a final")
    p.add_argument("--eval-seeds", type=int, default=2, help="duas partidas por seed")
    p.add_argument("--eval-seed-start", type=int, default=20000)
    p.add_argument("--eval-opponent", choices=("random", "heuristic"), default="heuristic")
    p.add_argument("--out", default="checkpoints/random")
    p.add_argument("--resume", help="resume.pt: retoma rede/otimizador; policy.pt: só inicializa a rede")
    args = p.parse_args(argv)
    for key in ("episodes", "rollout", "epochs", "batch_size", "threads", "max_steps", "eval_seeds"):
        if getattr(args, key) <= 0: p.error(f"--{key.replace('_', '-')} deve ser positivo")
    if not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        p.error("gamma e gae-lambda devem estar entre 0 e 1")
    if args.max_minutes < 0 or args.max_updates < 0 or args.eval_every < 0:
        p.error("limites não podem ser negativos")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    if (out / "resume.pt").exists() and not args.resume:
        raise SystemExit("A pasta já tem treino. Use --resume ou escolha outro --out.")
    if (out / "resume.pt").exists() and Path(args.resume).resolve() != (out / "resume.pt").resolve():
        raise SystemExit("Para continuar nesta pasta, retome seu próprio resume.pt. Para outro modelo use nova pasta.")
    out.mkdir(parents=True, exist_ok=True)
    cfg = TankGridConfig(seed=args.seed, opponent=args.opponent, max_steps=args.max_steps,
                         control="team", auto_upgrade=True, view_size=15)
    env = TankGridEnv(config=cfg)
    net = PolicyNet().to(device)
    # Inicialização com logits pequenos evita preferência arbitrária forte.
    nn.init.orthogonal_(net.actor.weight, gain=0.01)
    nn.init.zeros_(net.actor.bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    counters = {"episodes_completed": 0, "episodes_started": 0, "decisions": 0, "updates": 0}
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if state.get("architecture") != ARCHITECTURE:
            raise SystemExit("Não é um checkpoint do Gustavo; pesos do Matheus não são compatíveis com esta CNN.")
        net.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
            for group in optimizer.param_groups: group["lr"] = args.lr
            counters.update(state["counters"])
            if state.get("seed") != args.seed:
                raise SystemExit("Na retomada use a mesma --seed do treino original.")
            torch.set_rng_state(state["torch_rng"].cpu())
            if device.type == "cuda" and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        print("Retomada: rede carregada; a próxima partida começa do início.", flush=True)
    arguments = {**vars(args), "resolved_device": str(device), "architecture": ARCHITECTURE,
                 "parameters": sum(p.numel() for p in net.parameters()), "environment": cfg.to_dict()}
    with (out / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(arguments, ensure_ascii=False) + "\n")
    best_path = out / "best.json"
    signature = [args.eval_opponent, args.eval_seed_start, args.eval_seeds, 800, "sampled_both_sides"]
    best = None
    if best_path.exists():
        previous = json.loads(best_path.read_text(encoding="utf-8"))
        if previous.get("signature") != signature:
            raise SystemExit("A validação mudou. Escolha uma nova pasta --out para não comparar protocolos distintos.")
        best = tuple(previous["rank"])
    base_episodes, base_updates = counters["episodes_completed"], counters["updates"]
    started = time.perf_counter()
    last_eval = -1
    episode_return = 0.0

    def new_episode():
        counters["episodes_started"] += 1
        seed = args.seed + counters["episodes_started"]
        if args.eval_seed_start <= seed < args.eval_seed_start + args.eval_seeds or 30000 <= seed < 50000:
            raise RuntimeError("Seed de treino entrou na faixa reservada de avaliação. Inicie outra execução com nova faixa.")
        return env.reset(seed=seed)[0]

    def payload():
        return {"model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "architecture": ARCHITECTURE, "algorithm": "ppo_gae", "obs_shape": (41, 15, 15),
                "n_actions": 81, "counters": dict(counters), "seed": args.seed,
                "opponent": args.opponent, "hyperparameters": vars(args)}

    def save():
        model = payload()
        atomic_save(model, out / "policy.pt")
        atomic_save({**model, "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, out / "resume.pt")

    def validate():
        nonlocal best, last_eval
        print("Validação: pesos congelados, sementes separadas, dois lados...", flush=True)
        net.eval()
        rows = series(ValidationPolicy(net, device), args.eval_opponent,
                      args.eval_seed_start, args.eval_seeds, verbose=False)
        net.train()
        metrics = summarize(rows)
        rank = (metrics["points_per_match"], metrics["mean_margin"])
        append_csv(out / "validation.csv", {"update": counters["updates"], **metrics})
        if best is None or rank > best:
            best = rank
            atomic_save(payload(), out / "best.pt")
            best_path.write_text(json.dumps({"signature": signature, "rank": rank,
                "update": counters["updates"], "summary": metrics, "matches": rows},
                indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print("Novo best.pt (melhor entre os checkpoints avaliados neste protocolo).", flush=True)
        print(f"Validação: {metrics}", flush=True)
        last_eval = counters["updates"]

    print(f"PPO CNN | device={device} | parâmetros={arguments['parameters']} | adversário={args.opponent}", flush=True)
    print("policy.pt = último; resume.pt = continuação; best.pt = seleção por validação.", flush=True)
    obs = new_episode()
    try:
        while counters["episodes_completed"] - base_episodes < args.episodes:
            if args.max_minutes and time.perf_counter() - started >= args.max_minutes * 60: break
            if args.max_updates and counters["updates"] - base_updates >= args.max_updates: break
            observations, actions, logs, rewards, values, next_values, terminals, ends = ([] for _ in range(8))
            for _ in range(args.rollout):
                with torch.no_grad():
                    x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    logits, value = net.actor_critic(x)
                    distribution = torch.distributions.Categorical(logits=logits)
                    action = distribution.sample()
                    log = distribution.log_prob(action)
                next_obs, reward, terminated, truncated, info = env.step(int(action.item()))
                done = terminated or truncated
                with torch.no_grad():
                    next_value = 0.0 if terminated else float(net.actor_critic(
                        torch.as_tensor(next_obs, dtype=torch.float32, device=device).unsqueeze(0))[1].item())
                observations.append(obs)
                actions.append(int(action.item())); logs.append(float(log.item()))
                rewards.append(float(reward)); values.append(float(value.item())); next_values.append(next_value)
                terminals.append(float(terminated)); ends.append(float(done))
                counters["decisions"] += 1
                episode_return += reward
                obs = next_obs
                if done:
                    counters["episodes_completed"] += 1
                    row = {"episode": counters["episodes_completed"], "seed": args.seed + counters["episodes_started"],
                           "opponent": args.opponent, "return": float(episode_return), "winner": info["winner"],
                           "score_blue": info["score"][0], "score_red": info["score"][1],
                           "world_steps": info["step"], "decisions": counters["decisions"]}
                    append_csv(out / "episodes.csv", row)
                    print(f"ep={row['episode']} retorno={episode_return:.3f} placar={row['score_blue']}-{row['score_red']}", flush=True)
                    episode_return = 0.0
                    if counters["episodes_completed"] - base_episodes >= args.episodes: break
                    obs = new_episode()
                if args.max_minutes and time.perf_counter() - started >= args.max_minutes * 60: break
            advantages, returns = calculate_gae(rewards, values, next_values, terminals, ends, args.gamma, args.gae_lambda)
            stats = ppo_update(net, optimizer, observations, actions, logs, advantages, returns, args, device)
            counters["updates"] += 1
            append_csv(out / "updates.csv", {"update": counters["updates"], "decisions": counters["decisions"], **stats})
            save()
            print(f"update={counters['updates']} decisões={counters['decisions']} "
                  f"entropia={stats['entropy']:.3f} KL={stats['approx_kl']:.5f} "
                  f"min={(time.perf_counter()-started)/60:.2f}", flush=True)
            if args.eval_every and counters["updates"] % args.eval_every == 0:
                validate()
        if args.eval_every and counters["updates"] != last_eval and counters["updates"] > base_updates:
            validate()
    except KeyboardInterrupt:
        print("Interrompido: preservando os pesos atuais; próxima retomada inicia nova partida.", flush=True)
        save()
    finally:
        env.close()
    print(f"Finalizado: {out}. Tempo desta execução: {(time.perf_counter()-started)/60:.2f} min.", flush=True)
    if not (out / "best.pt").exists():
        print("Sem best.pt: não houve validação. policy.pt não foi selecionado como melhor.")


if __name__ == "__main__":
    main()
