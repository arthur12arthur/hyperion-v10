"""
Hyperion V10 — Pipeline Évaluation Soir (20h00)
Point d'entrée : python evening_eval.py [--date YYYY-MM-DD] [--force]
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils.logger import log_section
from src.evaluation.agent_h import AgentH


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperion V10 — Évaluation soir")
    parser.add_argument(
        "--date",
        type=str,
        help="Date YYYY-MM-DD (défaut : aujourd'hui, ou veille si lancé avant 12h UTC)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ré-évaluer même si une évaluation existe déjà pour cette date",
    )
    args = parser.parse_args()

    if args.date:
        try:
            datetime.strptime(args.date, "%Y-%m-%d")
        except ValueError:
            print(
                f"Format de date invalide : {args.date} (attendu YYYY-MM-DD)",
                file=sys.stderr,
            )
            sys.exit(1)

    display_date = AgentH.resolve_target_date(args.date)
    log_section(f"HYPERION V10 — Évaluation soir {display_date}")

    # Créer les dossiers nécessaires
    for d in ["data/backups", "logs", "backup/telegram"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    agent = AgentH()
    success = agent.run_evening_pipeline(date_str=args.date, force=args.force)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
