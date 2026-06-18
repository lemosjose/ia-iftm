"""Entry point principal do projeto."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
def _run_poe(task: str) -> None:
    """Roda uma task do poe via subprocess."""
    print(f"Executando: uv run poe {task}")
    try:
        subprocess.run(["uv", "run", "poe", task], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Erro na task {task}: {e}")
        sys.exit(e.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classificador de Gado — Ferramenta Geral"
    )
    subparsers = parser.add_subparsers(dest="comando", help="Comandos disponíveis")

    # Comando de teste (test_cattle.py)
    subparsers.add_parser("test", help="Roda o smoke test da pipeline (test_cattle.py)")

    # Comando de treino (train.py)
    subparsers.add_parser("train", help="Treina o modelo (train.py)")

    # Comando de API (main.py)
    subparsers.add_parser("api", help="Inicia a API web (api/main.py)")

    # Comando de visualização 31 minutos
    subparsers.add_parser("vis31", help="Visualiza personagens do 31 Minutos")

    # Comando web (abre no navegador)
    subparsers.add_parser("web", help="Inicia a API e abre a interface no navegador")

    # Comando all
    subparsers.add_parser("all", help="Roda testes e depois inicia a API")

    args = parser.parse_args()

    if args.comando == "test":
        _run_poe("test")
    elif args.comando == "train":
        _run_poe("train")
    elif args.comando == "api":
        _run_poe("api")
    elif args.comando == "web":
        import threading
        import time
        import webbrowser

        def _open_browser():
            time.sleep(1.5)
            webbrowser.open("http://localhost:8000")

        threading.Thread(target=_open_browser, daemon=True).start()
        _run_poe("api")
    elif args.comando == "vis31":
        _run_poe("vis31")
    elif args.comando == "all":
        print("Rodando testes gerais primeiro...")
        _run_poe("test")
        print("\nTestes OK! Iniciando API...")
        _run_poe("api")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
