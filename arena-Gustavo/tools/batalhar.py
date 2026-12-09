"""Compara políticas congeladas ou política contra bot, com lados alternados."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.matches import ProcessPolicy, series, summarize, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent-a", default=str(ROOT))
    p.add_argument("--weights-a", required=True)
    p.add_argument("--agent-b")
    p.add_argument("--weights-b")
    p.add_argument("--opponent", choices=("random", "heuristic", "idle"))
    p.add_argument("--seeds", type=int, default=10, help="cada seed gera duas partidas, trocando os lados")
    p.add_argument("--seed-start", type=int, default=40000)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--only-blue", action="store_true")
    p.add_argument("--action-timeout", type=float, default=2.0)
    p.add_argument("--match-timeout", type=float, default=300.0)
    p.add_argument("--replays")
    p.add_argument("--out", default="resultados/batalha.json")
    args = p.parse_args()
    if args.seeds < 1 or args.max_steps < 1:
        p.error("--seeds e --max-steps devem ser positivos")
    if args.agent_b and args.opponent:
        p.error("use --agent-b OU --opponent")
    if bool(args.agent_b) != bool(args.weights_b):
        p.error("--agent-b e --weights-b devem ser informados juntos")
    if not args.agent_b and not args.opponent:
        args.opponent = "heuristic"
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        p.error(f"O resultado já existe: {output}; escolha outro --out para preservar o histórico.")
    a = b = None
    try:
        a = ProcessPolicy(args.agent_a, args.weights_a, args.action_timeout)
        b = ProcessPolicy(args.agent_b, args.weights_b, args.action_timeout) if args.agent_b else args.opponent
        rows = series(a, b, args.seed_start, args.seeds, not args.only_blue,
                      args.max_steps, args.replays, args.match_timeout)
        summary = summarize(rows)
        data = {"kind": "local_evaluation_not_official_validator", "arguments": vars(args),
                "agent_a_sha256": sha256(Path(args.agent_a) / "agent.py"),
                "weights_a_sha256": sha256(args.weights_a),
                "agent_b_sha256": sha256(Path(args.agent_b) / "agent.py") if args.agent_b else None,
                "weights_b_sha256": sha256(args.weights_b) if args.weights_b else None,
                "summary": summary, "matches": rows}
        output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Resultados: {output} e {output.with_suffix('.csv')}")
        if args.max_steps != 800:
            print("ATENÇÃO: partida reduzida; estes números não medem o desempenho nas regras completas.")
    except (FileNotFoundError, RuntimeError, TimeoutError, EOFError, OSError, ValueError) as exc:
        raise SystemExit(f"Batalha não concluída: {exc}. Não conte como comparação válida.") from exc
    finally:
        if a is not None: a.close()
        if isinstance(b, ProcessPolicy): b.close()


if __name__ == "__main__":
    main()
