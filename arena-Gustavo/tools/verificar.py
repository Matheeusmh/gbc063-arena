"""Verificações adicionais; não substituem o validador oficial do torneio."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from tools.matches import ProcessPolicy, valid_action


def check_sources():
    manifest = json.loads((ROOT / "docs/originais_sha256.json").read_text())
    for name, expected in manifest.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Arquivo oficial alterado: {name}")
    actual_engine = {p.relative_to(ROOT).as_posix() for p in (ROOT / "tankgrid").rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    if actual_engine != {n for n in manifest if n.startswith('tankgrid/')}:
        raise ValueError("Arquivos extras/ausentes em tankgrid/.")
    tree = ast.parse((ROOT / "agent.py").read_text(encoding="utf-8"))
    allowed = {"__future__", "numpy", "torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import): names = [a.name.split('.')[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom): names = [(node.module or '').split('.')[0]]
        else: continue
        if any(n not in allowed for n in names):
            raise ValueError(f"Import inesperado no agente: {names}")
    print("Fontes: motor, regras, versões, play.py e submit.py idênticos aos originais.")
    print("Importações do agente: somente NumPy/PyTorch e __future__ (checagem estática limitada).")


def check_weights(weights):
    from agent import Agent
    from tankgrid import TankGridConfig
    from tankgrid.env import TankGridEnv
    env = TankGridEnv(TankGridConfig(opponent="random", max_steps=30))
    agent = Agent(str(weights), "cpu")
    obs, _ = env.reset(seed=123)
    agent.reset(999)
    sequence1 = [agent.act(obs) for _ in range(30)]
    agent.reset(999)
    assert sequence1 == [agent.act(obs) for _ in range(30)], "reset(seed) não reprodutível"
    timings = []
    for _ in range(80):
        start = time.perf_counter()
        action = valid_action(agent.act(obs))
        timings.append((time.perf_counter() - start) * 1000)
        obs, _, done, truncated, _ = env.step(action)
        if done or truncated: break
    env.close()
    # Testa outro caminho absoluto e importação em processo novo.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copy2(ROOT / "agent.py", folder / "agent.py")
        shutil.copy2(weights, folder / "pesos_renomeados.pt")
        process = ProcessPolicy(folder, folder / "pesos_renomeados.pt")
        try:
            process.reset(123)
            valid_action(process.act(obs))
        finally: process.close()
    print(f"Contrato básico e caminho realocados: OK. Ações CPU mediana={np.median(timings):.3f}ms, "
          f"p95={np.percentile(timings,95):.3f}ms, máximo={max(timings):.3f}ms.")
    print("Tempos desta máquina; limite por ação do evento não foi publicado neste pacote.")


def check_zip(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if set(names) != {"agent.py", "policy.pt", "equipe.json"} or len(names) != 3:
            raise ValueError(f"ZIP Gustavo deve conter exatamente três arquivos planos. Encontrados: {names}")
        if z.getinfo("policy.pt").file_size > 50 * 1024 * 1024:
            raise ValueError("Pesos excedem 50 MiB")
        if Path(path).stat().st_size > 60 * 1024 * 1024:
            raise ValueError("ZIP excede 60 MiB")
        if z.read("agent.py") != (ROOT / "agent.py").read_bytes():
            raise ValueError("agent.py do ZIP não corresponde ao Gustavo")
        from submit import load_team
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            z.extractall(folder)
            load_team(folder / "equipe.json")
            process = ProcessPolicy(folder, folder / "policy.pt")
            try:
                process.reset(3)
                valid_action(process.act(np.zeros((41, 15, 15), dtype=np.float32)))
            finally: process.close()
    print("ZIP: conteúdo, tamanho, equipe e carregamento realocado OK.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights")
    p.add_argument("--zip")
    p.add_argument("--versions", action="store_true")
    args = p.parse_args()
    try:
        check_sources()
        if args.versions:
            from submit import check_versions
            check_versions(strict=True)
        if args.weights: check_weights(Path(args.weights))
        if args.zip: check_zip(Path(args.zip))
    except (ValueError, AssertionError, FileNotFoundError) as exc:
        raise SystemExit(f"FALHOU: {exc}") from exc
    print("Estas verificações locais não garantem aprovação ou vitória no torneio.")


if __name__ == "__main__":
    main()
