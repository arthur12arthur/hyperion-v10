"""
Hyperion V10 — DataFilter
Filtrage préalable des partants avant analyse lourde.
Élimine les outsiders irréalistes, conserve au minimum N chevaux.
"""

import re
from collections import Counter
from typing import Any, Optional

from ..utils.config import config
from ..utils.logger import logger, log_success, log_warning


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        if isinstance(val, str):
            val = val.replace(" ", "").replace(",", ".").strip()
        return float(val)
    except (ValueError, TypeError):
        return default


class DataFilter:
    """Filtre préalable des partants."""

    def __init__(self):
        self.min_retenus = config.get("filter.min_chevaux_retenus", 5)
        self.force_keep_top = config.get("filter.force_keep_top_by_cote", 5)
        self.gains_min = config.get("filter.elimination.gains_min", 10000)
        self.place_max = config.get("filter.elimination.derniere_place_max", 8)
        self.nb_courses_check = config.get("filter.elimination.nb_courses_forme_check", 3)
        self.cote_max = config.get("filter.elimination.cote_implicite_max", 50.0)
        logger.info("✅ DataFilter initialisé")

    # ── API publique ──────────────────────────────────────────

    def filter_chevaux(
        self,
        chevaux: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Filtre les chevaux selon les critères d'élimination.

        Args:
            chevaux: Liste brute des partants

        Returns:
            (chevaux_retenus, chevaux_elimines)
            Chaque éliminé : {'cheval': dict, 'motifs': [str], 'score': int}
        """
        if not chevaux:
            return [], []

        logger.info(f"🔍 Filtrage préalable sur {len(chevaux)} partants")

        # Évaluation individuelle
        evaluations = []
        for ch in chevaux:
            score, motifs = self._evaluate(ch)
            evaluations.append({
                "cheval": ch,
                "score": score,
                "motifs": motifs,
                "elimine": score >= 3,
            })

        # Trier par cote croissante (favoris en premier)
        evaluations.sort(
            key=lambda x: _safe_float(x["cheval"].get("cote"), 999.0) or 999.0
        )

        # Forcer conservation du top N par cote
        for i in range(min(self.force_keep_top, len(evaluations))):
            if evaluations[i]["elimine"]:
                evaluations[i]["elimine"] = False
                evaluations[i]["motifs"].append("⚠️ CONSERVÉ (top cote)")

        retenus = [e["cheval"] for e in evaluations if not e["elimine"]]
        elimines = [
            {"cheval": e["cheval"], "motifs": e["motifs"], "score": e["score"]}
            for e in evaluations if e["elimine"]
        ]

        # Garantir le minimum
        if len(retenus) < self.min_retenus:
            manquants = self.min_retenus - len(retenus)
            elimines.sort(key=lambda x: x["score"])
            for _ in range(min(manquants, len(elimines))):
                reintegre = elimines.pop(0)
                retenus.append(reintegre["cheval"])
                log_warning(
                    f"⚠️ Réintégration {reintegre['cheval'].get('nom', '?')} "
                    f"(minimum {self.min_retenus} chevaux requis)"
                )

        log_success(f"Filtre : {len(retenus)} retenus, {len(elimines)} éliminés")
        return retenus, elimines

    # ── Évaluation individuelle ───────────────────────────────

    def _evaluate(self, cheval: dict[str, Any]) -> tuple[int, list[str]]:
        """
        Évalue un cheval et retourne (score_elimination, motifs).
        score >= 3 → éliminé.
        """
        motifs: list[str] = []
        score = 0

        forme = str(cheval.get("forme") or "")
        gains = _safe_float(cheval.get("gains_totaux"), 0.0) or 0.0
        cote = _safe_float(cheval.get("cote"))

        positions = _parse_forme(forme) if forme else []

        # Critère 1 : Gains faibles ET mauvaises places récentes
        if gains < self.gains_min and positions:
            dernieres = positions[: self.nb_courses_check]
            if all(p > self.place_max for p in dernieres):
                motifs.append(
                    f"Gains < {self.gains_min} FCFA ET "
                    f"aucun top {self.place_max} sur {len(dernieres)} dernières courses"
                )
                score += 1

        # Critère 2 : Cote outsider extrême
        if cote is not None and cote > self.cote_max:
            motifs.append(f"Cote > {self.cote_max} (outsider extrême)")
            score += 1

        # Critère 3 : Aucune forme disponible
        if not forme or len(forme.strip()) < 2 or not positions:
            motifs.append("Aucune forme récente disponible")
            score += 1

        # Critère 4 : Forme catastrophique (tout > 10e)
        if positions and len(positions) >= 3 and all(p > 10 for p in positions[:5]):
            motifs.append("Forme catastrophique (toutes places > 10e)")
            score += 2

        return score, motifs

    # ── Stats filtrage ────────────────────────────────────────

    def get_stats(self, elimines: list[dict[str, Any]]) -> dict[str, Any]:
        """Génère des statistiques de filtrage."""
        if not elimines:
            return {"nb_elimines": 0, "motifs_frequents": []}
        all_motifs = []
        for e in elimines:
            all_motifs.extend(e.get("motifs", []))
        motifs_count = Counter(all_motifs)
        return {
            "nb_elimines": len(elimines),
            "motifs_frequents": motifs_count.most_common(5),
            "score_moyen": sum(e.get("score", 0) for e in elimines) / len(elimines),
        }


# ── Utilitaires ────────────────────────────────────────────────

_NON_PLACE_POS = 11  # En musique hippique française, '0' = non classé (>= 10e)
_INCIDENT_POS = 99   # Disqualifié (D), Arrêté (A), Tombé (T), Refusé (R)


def _token_to_position(token: str) -> Optional[int]:
    """Convertit un token individuel de musique en position entière."""
    t = token.strip()
    if not t:
        return None
    # Incident : D/Da/Dm, A/Ap/Ah, T/Th/Ts, R (refusé)
    if re.match(r"^[ADTRadtr]", t):
        return _INCIDENT_POS
    # Chiffre(s) éventuellement suivi(s) d'une lettre de discipline (p, a, m, h, s, c)
    m = re.match(r"^(\d+)", t)
    if m:
        pos = int(m.group(1))
        return _NON_PLACE_POS if pos == 0 else pos
    return None


def _parse_forme(forme: str) -> list[int]:
    """
    Parse une chaîne de musique hippique (LONAB / PMU) en liste de positions.
    Gère tous les formats observés :
    - Séparés par points/espaces/tirets : "4.5.4.3.6", "0.0.1.A.1", "3.D.2.1.1"
    - Compacts avec discipline : "1p2p3p4a5p", "0p0p2p7p5p", "1aDa2m3p"
    - Compacts chiffres + incidents : "0090D", "6D34D", "42111"
    - Marqueurs d'année ignorés : "(25)1p2p"

    Conventions :
    - '0' (non-placé, 10e ou au-delà) → 11
    - 'D', 'A', 'T', 'R' (disqualifié/arrêté/tombé/refusé) → 99
    """
    if not forme or not isinstance(forme, str):
        return []

    # Retirer les marqueurs d'année entre parenthèses ex: "(25)" ou "(2025)"
    cleaned = re.sub(r"\(\d+\)", " ", forme).strip()
    if not cleaned:
        return []

    positions: list[int] = []

    # Cas 1 : chaîne avec séparateurs explicites (., espace, virgule, tiret, slash)
    if re.search(r"[.\s,\-/]", cleaned):
        for raw_tok in re.split(r"[.\s,\-/]+", cleaned):
            pos = _token_to_position(raw_tok)
            if pos is not None:
                positions.append(pos)
        return positions

    # Cas 2 : chaîne compacte sans séparateur (ex: "1p5p1p1p7p", "1aDa2m", "6D34D", "42111")
    # Chaque course est soit un chiffre suivi d'une lettre de discipline (p/a/m/h/s/c),
    # soit un incident (D/A/T/R éventuellement suivi d'une discipline), soit un chiffre isolé.
    for tok in re.findall(r"\d[pamhscPAMHSC]|[ADTR][pamhsc]?|\d|[adtr]", cleaned):
        pos = _token_to_position(tok)
        if pos is not None:
            positions.append(pos)

    return positions
