"""Preenche os dois integrantes sem inventar nomes ou matrículas."""
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "equipe.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    def ask(label, previous):
        answer = input(f"{label}" + (f" [{previous}]" if previous else "") + ": ").strip()
        value = answer or previous
        if not value or value == "000000" or "PREENCHER" in value.upper() or "NOME DO TIME" in value.upper():
            raise SystemExit("Campo obrigatório não preenchido. Rode novamente; o arquivo não foi alterado.")
        return value
    data["time"] = ask("Nome do time", "" if data["time"] == "NOME DO TIME" else data["time"])
    data["integrantes"] = [
        {"nome": ask(f"Nome completo do integrante {i+1}", m.get("nome", "")),
         "matricula": ask(f"Matrícula do integrante {i+1}", m.get("matricula", ""))}
        for i, m in enumerate(data["integrantes"])
    ]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Atualizado: {path}. Confira os dois integrantes antes de enviar.")


if __name__ == "__main__":
    main()
