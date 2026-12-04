"""
Hyperion V10 — AgentH (Auto-Évaluation)
Pipeline soir 20h00 : récupération résultats PMU → comparaison → score J/30.
"""

import html
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Tuple

import requests

from ..utils.config import config
from ..utils.logger import logger, log_success, log_warning
from ..storage.firebase_manager import FirebaseManager
from ..output.telegram_bot import TelegramBot


_HIPPO_STOPWORDS = frozenset({
    "hippodrome", "de", "du", "des", "la", "le", "les", "d", "l", "sur", "en", "paris",
})
_COURSE_STOPWORDS = frozenset({
    "prix", "grand", "course", "de", "du", "des", "la", "le", "les", "d", "l",
    "et", "a", "au", "aux", "en", "sur", "par", "pour", "qatar", "sumbe",
})


@dataclass
class ExternalSourceResult:
    source: str
    predicted_winner: Optional[int]
    predicted_top5: list[int]
    top1_correct: Optional[bool] = None
    top3_score: int = 0  # 0-3

    def compute(self, official_winner: Optional[int], official_top3: list[int]) -> None:
        if self.predicted_winner and official_winner:
            self.top1_correct = self.predicted_winner == official_winner
        self.top3_score = len(set(self.predicted_top5[:3]) & set(official_top3))


@dataclass
class CourseEvaluation:
    course_id: str
    is_lonab: bool
    predicted_winner: Optional[int]
    official_winner: Optional[int]
    predicted_top3: list[int]
    official_top3: list[int]
    top1_correct: Optional[bool] = None
    top3_score: int = 0  # 0-3
    external_results: list[ExternalSourceResult] = field(default_factory=list)

    def compute(self) -> None:
        if self.predicted_winner and self.official_winner:
            self.top1_correct = self.predicted_winner == self.official_winner
        self.top3_score = len(set(self.predicted_top3) & set(self.official_top3))


@dataclass
class DayEvaluation:
    date_str: str
    day_number: int
    courses: list[CourseEvaluation] = field(default_factory=list)
    score_top1_jour: float = 0.0
    score_top3_jour: float = 0.0
    running_top1: float = 0.0
    running_top3: float = 0.0
    lonab_top1_correct: Optional[bool] = None


class AgentH:
    """
    Agent d'auto-évaluation quotidienne (pipeline soir).

    Étapes :
    1. Résoudre la date cible (gère les crons GitHub retardés après minuit UTC)
    2. Charger prédictions matin depuis backup/Firestore
    3. Récupérer résultats officiels via l'API JSON PMU (matching par nom de
       course, hippodrome normalisé et numéro de course)
    4. Comparer et calculer scores (idempotent : pas de double comptage)
    5. Mettre à jour scores cumulés J/30 + sources externes
    6. Envoyer rapport soir Telegram
    """

    RESULTATS_URL = "https://www.pmu.fr/turf/today/resultats"

    PROGRAMME_API = "https://offline.turfinfo.api.pmu.fr/rest/client/61/programme/{ddmmyyyy}"
    PARTICIPANTS_API = (
        "https://offline.turfinfo.api.pmu.fr/rest/client/61/programme/"
        "{ddmmyyyy}/R{r}/C{c}/participants"
    )

    def __init__(self):
        self.firebase = FirebaseManager()
        self.telegram = TelegramBot()
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "fr-FR,fr;q=0.9",
        }
        logger.info("✅ AgentH (auto-évaluation) initialisé")

    # ── Résolution de date (résilient au décalage cron UTC) ───

    @staticmethod
    def resolve_target_date(
        date_str: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> str:
        """
        Détermine la date à évaluer.
        Si `date_str` n'est pas fourni et que l'exécution a lieu avant 12h UTC
        (cas fréquent d'un cron GitHub Actions 20h00 retardé après minuit),
        cible automatiquement la veille.
        """
        if date_str:
            return date_str
        now = now_utc or datetime.now(timezone.utc)
        if now.hour < 12:
            yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
            logger.info(
                f"⏰ Exécution matinale ({now.strftime('%H:%M')} UTC) — "
                f"bascule automatique sur la veille : {yesterday}"
            )
            return yesterday
        return now.strftime("%Y-%m-%d")

    # ── API publique ──────────────────────────────────────────

    def run_evening_pipeline(
        self,
        date_str: Optional[str] = None,
        force: bool = False,
    ) -> bool:
        """
        Lance le pipeline complet d'évaluation du soir.

        Args:
            date_str: Date YYYY-MM-DD (défaut : aujourd'hui ou veille si < 12h UTC)
            force: Si True, ré-évalue même si une évaluation existe déjà

        Returns:
            True si succès (ou aucune course prévue / déjà évaluée),
            False si des prédictions existent mais les résultats PMU sont inaccessibles.
        """
        explicit_date = date_str is not None
        date_str = self.resolve_target_date(date_str)

        logger.info(f"📊 AgentH — Évaluation du soir : {date_str}")

        # 1. Charger prédictions
        predictions = self.firebase.load_predictions(date_str)

        # Si aucune prédiction aujourd'hui en mode automatique, vérifier la veille non évaluée
        if not predictions and not explicit_date:
            prev_date = (
                datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=1)
            ).strftime("%Y-%m-%d")
            if not self.firebase.has_evaluation(prev_date):
                prev_preds = self.firebase.load_predictions(prev_date)
                if prev_preds:
                    logger.info(
                        f"🔄 Aucune prédiction pour {date_str} — "
                        f"rattrapage de la veille non évaluée : {prev_date}"
                    )
                    date_str = prev_date
                    predictions = prev_preds

        if not predictions:
            logger.info(f"ℹ️  Aucune prédiction trouvée pour {date_str} — rien à évaluer")
            self.telegram.send_message_sync(
                f"ℹ️ <b>HYPERION V10</b>\nAucune prédiction à évaluer pour le {date_str}."
            )
            return True

        # 1bis. Idempotence : éviter le double comptage d'une journée déjà évaluée
        if not force and self.firebase.has_evaluation(date_str):
            logger.info(f"ℹ️  Évaluation déjà enregistrée pour {date_str} — ignorée")
            return True

        # 2. Récupérer résultats officiels (avec retry)
        results = self._scrape_results_with_retry(date_str, predictions)
        if not results:
            log_warning("Résultats PMU indisponibles — évaluation reportée")
            self.telegram.send_message_sync(
                f"⚠️ <b>HYPERION V10</b>\n"
                f"Résultats PMU non disponibles pour le {date_str}.\n"
                "Évaluation reportée."
            )
            return False

        # Sauvegarder les résultats officiels bruts
        for cid, res in results.items():
            self.firebase.save_result(
                date_str=date_str,
                course_id=cid,
                ordre_arrivee=res.get("ordre_arrivee", []),
                gagnant_numero=res.get("gagnant_numero", 0),
                gagnant_nom=res.get("gagnant_nom", ""),
                top3=res.get("top3", []),
            )

        # 3. Scores cumulés précédents
        running = self.firebase.load_running_scores()
        day_number = int(running.get("days_evaluated", 0)) + 1

        # 4. Évaluer
        day_eval = self._evaluate(date_str, day_number, predictions, results, running)

        # 5. Sauvegarder
        self.firebase.save_evaluation(
            date_str=date_str,
            day_number=day_number,
            score_top1=day_eval.score_top1_jour,
            score_top3=day_eval.score_top3_jour,
            running_top1=day_eval.running_top1,
            running_top3=day_eval.running_top3,
            details={"courses": [self._eval_to_dict(e) for e in day_eval.courses]},
        )

        new_running = {
            "running_top1": day_eval.running_top1,
            "running_top3": day_eval.running_top3,
            "days_evaluated": day_number,
        }
        self.firebase.save_running_scores(new_running)

        # 5bis. Scores cumulés par source externe
        running_external = self.firebase.load_running_external_scores()
        running_external = self._update_external_running_scores(day_eval, running_external)
        self.firebase.save_running_external_scores(running_external)

        # 6. Rapport soir Telegram
        msg = self._build_evening_report(day_eval, running_external)
        self.telegram.send_message_sync(msg)

        log_success(f"Évaluation J{day_number}/30 terminée ({date_str})")
        return True

    # ── Récupération résultats via l'API officielle PMU ───────

    def _scrape_results_with_retry(
        self, date_str: str, predictions: dict[str, Any], max_attempts: int = 3
    ) -> dict[str, Any]:
        """
        Récupère les résultats avec quelques tentatives rapprochées
        (reste bien sous le timeout 30 min du job GitHub Actions).
        """
        for attempt in range(1, max_attempts + 1):
            logger.info(f"🔍 Récupération résultats PMU (tentative {attempt}/{max_attempts})")
            results = self._fetch_results_via_pmu_api(date_str, predictions)
            if results:
                log_success(f"{len(results)} résultat(s) récupéré(s)")
                return results
            if attempt < max_attempts:
                wait = 180 * attempt  # 3 min, puis 6 min
                log_warning(f"Résultats non disponibles — retry dans {wait // 60} min")
                time.sleep(wait)

        return {}

    def _fetch_results_via_pmu_api(
        self, date_str: str, predictions: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Pour chaque course prédite, retrouve la réunion/course PMU officielle
        correspondante (par nom de course, hippodrome normalisé et numéro de
        course) et lit l'ordre d'arrivée réel depuis l'API PMU.
        """
        ddmmyyyy = datetime.strptime(date_str, "%Y-%m-%d").strftime("%d%m%Y")
        programme = self._fetch_json(self.PROGRAMME_API.format(ddmmyyyy=ddmmyyyy))
        if not programme:
            log_warning("Programme PMU du jour indisponible")
            return {}

        reunions = programme.get("programme", {}).get("reunions", [])
        if not reunions:
            log_warning("Programme PMU reçu mais vide (aucune réunion)")
            return {}

        results: dict[str, Any] = {}

        for course_id, pred in predictions.items():
            num_reunion = pred.get("numero_reunion")
            num_course = pred.get("numero_course")
            hippodrome = (pred.get("hippodrome") or "").strip()
            pred_course_name = (pred.get("course_id") or course_id or "").strip()

            match = self._locate_course(
                reunions=reunions,
                hippodrome=hippodrome,
                course_id=pred_course_name,
                num_course=num_course if isinstance(num_course, int) else None,
                num_reunion=num_reunion if isinstance(num_reunion, int) else None,
            )

            if not match:
                log_warning(
                    f"{course_id} : course introuvable au programme PMU du {date_str} "
                    f"(hippodrome='{hippodrome}', R={num_reunion}, C={num_course})"
                )
                continue

            matched_r, matched_c, course_obj = match
            participants = self._fetch_json(
                self.PARTICIPANTS_API.format(ddmmyyyy=ddmmyyyy, r=matched_r, c=matched_c)
            )

            ordre: list[int] = []
            gagnant_nom = ""
            if participants:
                ordre, gagnant_nom = self._extract_ordre_arrivee_with_winner(participants)

            # Fallback : lire ordreArrivee directement depuis le document programme
            if not ordre and course_obj:
                ordre = self._extract_ordre_arrivee_programme(course_obj)

            if not ordre:
                log_warning(
                    f"{course_id} : R{matched_r}C{matched_c} trouvée mais pas encore d'arrivée"
                )
                continue

            results[course_id] = {
                "ordre_arrivee": ordre,
                "gagnant_numero": ordre[0],
                "gagnant_nom": gagnant_nom,
                "top3": ordre[:3],
                "reunion_course": f"R{matched_r}C{matched_c}",
            }
            log_success(f"{course_id} → R{matched_r}C{matched_c} : arrivée {ordre[:5]}")

        return results

    def _locate_course(
        self,
        reunions: list[dict],
        hippodrome: str,
        course_id: str = "",
        num_course: Optional[int] = None,
        num_reunion: Optional[int] = None,
    ) -> Optional[Tuple[int, int, Optional[dict]]]:
        """
        Retrouve (num_reunion, num_course, course_dict) dans le programme PMU.

        Priorités :
        0. Correspondance directe sur le nom de la course (`libelle` / `libelleCourt`)
           boostée par l'hippodrome et `num_course` (fiable même quand `num_reunion` est None
           ou que l'hippodrome porte un suffixe comme DEAUVILLE-LA TOUQUES).
        1. Couple explicite (num_reunion, num_course) si tous deux connus.
        2. Réunion matchée par hippodrome normalisé + `num_course` connu (utilise
           `reunion['numOfficiel']`, jamais l'index enumerate).
        3. Réunion matchée par hippodrome normalisé → course Quinté+ de la réunion,
           sinon 1ère course de la réunion.
        """
        # Index des réunions par numOfficiel
        def reunion_num(reunion: dict, fallback_idx: int) -> int:
            n = reunion.get("numOfficiel")
            return int(n) if isinstance(n, int) and n > 0 else fallback_idx

        # ── Tier 0 : Matching par nom de course ───────────────
        if course_id:
            best_score = 0.0
            best_match: Optional[Tuple[int, int, dict]] = None

            for idx, reunion in enumerate(reunions, start=1):
                r_num = reunion_num(reunion, idx)
                h_score = self._hippodrome_score(reunion, hippodrome) if hippodrome else 0.0

                for course in reunion.get("courses", []) or []:
                    c_name_score = self._course_name_score(course, course_id)
                    if c_name_score < 0.60:
                        continue

                    c_num = course.get("numOrdre")
                    if not isinstance(c_num, int) or c_num <= 0:
                        continue
                    c_r_num = course.get("numReunion")
                    effective_r = int(c_r_num) if isinstance(c_r_num, int) and c_r_num > 0 else r_num

                    total = c_name_score + 0.25 * h_score
                    if num_course is not None and c_num == num_course:
                        total += 0.15
                    if num_reunion is not None and effective_r == num_reunion:
                        total += 0.10

                    if total > best_score:
                        best_score = total
                        best_match = (effective_r, c_num, course)

            if best_match is not None:
                return best_match

        # ── Tier 1 : (num_reunion, num_course) explicites ─────
        if isinstance(num_reunion, int) and isinstance(num_course, int):
            course_obj = self._find_course_obj(reunions, num_reunion, num_course)
            return (num_reunion, num_course, course_obj)

        # ── Tiers 2 & 3 : Matching par hippodrome normalisé ───
        if not hippodrome or hippodrome in ("?", "LONAB"):
            return None

        best_reunion: Optional[Tuple[float, int, dict]] = None
        for idx, reunion in enumerate(reunions, start=1):
            h_score = self._hippodrome_score(reunion, hippodrome)
            if h_score >= 0.50:
                r_num = reunion_num(reunion, idx)
                # Préférer meilleur score, puis plus petit numOfficiel (R1 en priorité)
                if best_reunion is None or (h_score, -r_num) > (best_reunion[0], -best_reunion[1]):
                    best_reunion = (h_score, r_num, reunion)

        if best_reunion is None:
            return None

        _, r_num, reunion = best_reunion
        courses_list = reunion.get("courses", []) or []

        # Tier 2 : num_course capturé le matin
        if isinstance(num_course, int) and num_course > 0:
            course_obj = next(
                (c for c in courses_list if c.get("numOrdre") == num_course),
                None,
            )
            return (r_num, num_course, course_obj)

        # Tier 3 : chercher la course Quinté+ dans cette réunion, sinon C1
        for c in courses_list:
            if self._is_quinte_course(c):
                c_num = c.get("numOrdre")
                if isinstance(c_num, int) and c_num > 0:
                    return (r_num, c_num, c)

        first_course = next((c for c in courses_list if c.get("numOrdre") == 1), None)
        if first_course is None and courses_list:
            first_course = courses_list[0]
        c_num = first_course.get("numOrdre", 1) if first_course else 1
        return (r_num, int(c_num), first_course)

    @staticmethod
    def _find_course_obj(
        reunions: list[dict], num_reunion: int, num_course: int
    ) -> Optional[dict]:
        for idx, reunion in enumerate(reunions, start=1):
            r_num = reunion.get("numOfficiel") or idx
            if r_num == num_reunion:
                for c in reunion.get("courses", []) or []:
                    if c.get("numOrdre") == num_course:
                        return c
        return None

    @staticmethod
    def _is_quinte_course(course: dict) -> bool:
        for pari in course.get("paris", []) or []:
            tp = str(pari.get("typePari", "")).upper()
            if "QUINTE" in tp:
                return True
        cat = str(course.get("categorieParticularite", "")).upper()
        return "QUINTE" in cat

    @classmethod
    def _hippodrome_names(cls, reunion: dict) -> list[str]:
        """Retourne toutes les variantes normalisées du nom d'hippodrome PMU."""
        h = reunion.get("hippodrome")
        raw_names: list[str] = []
        if isinstance(h, dict):
            for key in ("libelleCourt", "libelleLong"):
                v = h.get(key)
                if v:
                    raw_names.append(str(v))
        elif h:
            raw_names.append(str(h))

        normalized: list[str] = []
        for raw in raw_names:
            n = cls._normalize_hippodrome(raw)
            if n and n not in normalized:
                normalized.append(n)
        return normalized

    @classmethod
    def _hippodrome_score(cls, reunion: dict, target_hippo: str) -> float:
        """Score de correspondance 0.0..1.0 entre une réunion PMU et un hippodrome LONAB."""
        target = cls._normalize_hippodrome(target_hippo)
        if not target:
            return 0.0

        candidates = cls._hippodrome_names(reunion)
        if not candidates:
            return 0.0

        target_tokens = {t for t in target.split() if t not in _HIPPO_STOPWORDS}
        best = 0.0

        for cand in candidates:
            if cand == target:
                return 1.0

            cand_tokens = {t for t in cand.split() if t not in _HIPPO_STOPWORDS}
            if target_tokens and cand_tokens:
                if target_tokens == cand_tokens:
                    best = max(best, 0.98)
                    continue
                inter = target_tokens & cand_tokens
                if inter:
                    # Distinction Deauville-Clairefontaine vs Deauville-La Touques
                    if "clairefontaine" in target_tokens and "clairefontaine" in cand_tokens:
                        best = max(best, 0.95)
                        continue
                    if "clairefontaine" in target_tokens and "clairefontaine" not in cand_tokens:
                        best = max(best, 0.55)
                        continue
                    if "clairefontaine" in cand_tokens and "clairefontaine" not in target_tokens:
                        best = max(best, 0.55)
                        continue
                    union = target_tokens | cand_tokens
                    jaccard = len(inter) / len(union)
                    containment = len(inter) / min(len(target_tokens), len(cand_tokens))
                    best = max(best, 0.55 + 0.35 * (0.5 * jaccard + 0.5 * containment))
                    continue

            # Fallback sous-chaîne directe (ex: "parislongchamp" vs "longchamp")
            if len(cand) >= 4 and len(target) >= 4 and (cand in target or target in cand):
                best = max(best, 0.85)

        return best

    @classmethod
    def _course_name_score(cls, course: dict, target_course_id: str) -> float:
        """Score de correspondance 0.0..1.0 entre une course PMU et un nom de course LONAB."""
        target = cls._normalize(target_course_id)
        if not target:
            return 0.0

        target_tokens = {t for t in target.split() if len(t) > 1 and t not in _COURSE_STOPWORDS}
        best = 0.0

        for key in ("libelle", "libelleCourt"):
            raw = course.get(key)
            if not raw:
                continue
            cand = cls._normalize(str(raw))
            if not cand:
                continue
            if cand == target:
                return 1.0
            if len(cand) >= 6 and len(target) >= 6 and (cand in target or target in cand):
                best = max(best, 0.90)
                continue
            cand_tokens = {t for t in cand.split() if len(t) > 1 and t not in _COURSE_STOPWORDS}
            if target_tokens and cand_tokens:
                inter = target_tokens & cand_tokens
                if inter:
                    overlap = len(inter) / max(len(target_tokens), len(cand_tokens))
                    contain = len(inter) / min(len(target_tokens), len(cand_tokens))
                    if contain >= 0.60 and overlap >= 0.45:
                        best = max(best, 0.60 + 0.30 * overlap)

        return best

    @staticmethod
    def _normalize(s: str) -> str:
        """Normalise une chaîne en ASCII minuscule sans ponctuation."""
        s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
        s = s.lower()
        s = re.sub(r"[-'’_/().,]+", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    @classmethod
    def _normalize_hippodrome(cls, s: str) -> str:
        """Normalise un nom d'hippodrome (retire le préfixe 'hippodrome de/du/des/d')."""
        n = cls._normalize(s)
        n = re.sub(r"^hippodrome\s+(?:de\s+la\s+|de\s+|du\s+|des\s+|d\s+)?", "", n)
        return n.strip()

    def _fetch_json(self, url: str) -> Optional[dict]:
        try:
            resp = requests.get(url, headers=self.headers, timeout=20)
            if resp.status_code != 200:
                log_warning(f"API PMU HTTP {resp.status_code} : {url}")
                return None
            return resp.json()
        except Exception as e:
            log_warning(f"Erreur appel API PMU ({url}) : {e}")
            return None

    @staticmethod
    def _extract_ordre_arrivee_api(participants_doc: dict) -> list[int]:
        """Extrait l'ordre d'arrivée depuis la réponse JSON /participants."""
        finishers = []
        for p in participants_doc.get("participants", []):
            pos = p.get("ordreArrivee")
            num = p.get("numPmu")
            if isinstance(pos, int) and pos > 0 and isinstance(num, int) and num > 0:
                finishers.append((pos, num))
        finishers.sort(key=lambda x: (x[0], x[1]))
        return [num for _, num in finishers]

    @staticmethod
    def _extract_ordre_arrivee_with_winner(participants_doc: dict) -> Tuple[list[int], str]:
        """Extrait (ordre_arrivee, nom_gagnant) depuis /participants."""
        finishers = []
        for p in participants_doc.get("participants", []):
            pos = p.get("ordreArrivee")
            num = p.get("numPmu")
            nom = str(p.get("nom") or "")
            if isinstance(pos, int) and pos > 0 and isinstance(num, int) and num > 0:
                finishers.append((pos, num, nom))
        finishers.sort(key=lambda x: (x[0], x[1]))
        if not finishers:
            return [], ""
        return [num for _, num, _ in finishers], finishers[0][2]

    @staticmethod
    def _extract_ordre_arrivee_programme(course_obj: dict) -> list[int]:
        """
        Fallback : extrait l'ordre d'arrivée directement depuis l'objet course
        du document programme PMU (format [[7], [10], [3]] ou [7, 10, 3]).
        """
        raw = course_obj.get("ordreArrivee")
        if not isinstance(raw, list) or not raw:
            return []
        ordre: list[int] = []
        for item in raw:
            if isinstance(item, list):
                for num in item:
                    if isinstance(num, int) and num > 0 and num not in ordre:
                        ordre.append(num)
            elif isinstance(item, int) and item > 0 and item not in ordre:
                ordre.append(item)
        return ordre

    # ── Évaluation ────────────────────────────────────────────

    def _evaluate(
        self,
        date_str: str,
        day_number: int,
        predictions: dict[str, Any],
        results: dict[str, Any],
        running: dict[str, Any],
    ) -> DayEvaluation:
        """Compare prédictions vs résultats et calcule les scores."""
        ev = DayEvaluation(date_str=date_str, day_number=day_number)
        nb = 0
        top1_ok = 0
        top3_total = 0

        for cid, pred in predictions.items():
            res = results.get(cid)
            if not res:
                continue

            pred_top5 = pred.get("predicted_top5", [])
            pred_winner = pred.get("predicted_winner")
            official_winner = res.get("gagnant_numero")
            official_top3 = res.get("top3", [])

            ce = CourseEvaluation(
                course_id=cid,
                is_lonab=pred.get("is_lonab", False),
                predicted_winner=pred_winner,
                official_winner=official_winner,
                predicted_top3=pred_top5[:3],
                official_top3=official_top3,
            )
            ce.compute()

            # Évaluation de chaque source externe pour cette course
            for src in pred.get("external_sources", []):
                nom = src.get("source")
                top5 = src.get("top5", [])
                if not nom or not top5:
                    continue
                esr = ExternalSourceResult(
                    source=nom,
                    predicted_winner=top5[0] if top5 else None,
                    predicted_top5=top5,
                )
                esr.compute(official_winner, official_top3)
                ce.external_results.append(esr)

            ev.courses.append(ce)

            nb += 1
            if ce.top1_correct:
                top1_ok += 1
            top3_total += ce.top3_score

            if ce.is_lonab:
                ev.lonab_top1_correct = ce.top1_correct

        if nb > 0:
            ev.score_top1_jour = round(top1_ok / nb, 4)
            ev.score_top3_jour = round(top3_total / (nb * 3), 4)
        else:
            ev.score_top1_jour = 0.0
            ev.score_top3_jour = 0.0

        # Scores cumulés (moyenne glissante)
        days_done = int(running.get("days_evaluated", 0))
        r_top1 = float(running.get("running_top1", 0.0))
        r_top3 = float(running.get("running_top3", 0.0))

        if days_done > 0:
            ev.running_top1 = round((r_top1 * days_done + ev.score_top1_jour) / (days_done + 1), 4)
            ev.running_top3 = round((r_top3 * days_done + ev.score_top3_jour) / (days_done + 1), 4)
        else:
            ev.running_top1 = ev.score_top1_jour
            ev.running_top3 = ev.score_top3_jour

        logger.info(
            f"J{day_number}: Top1={ev.score_top1_jour:.1%} ({top1_ok}/{nb}) | "
            f"Top3={ev.score_top3_jour:.1%} | "
            f"Cumulé Top1={ev.running_top1:.1%}"
        )
        return ev

    # ── Scores cumulés par source externe ──────────────────────

    def _update_external_running_scores(
        self, ev: DayEvaluation, running: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Met à jour, pour chaque source externe apparue aujourd'hui, son
        compteur cumulé (jours évalués, top1 corrects, top3 cumulés).
        """
        updated: dict[str, Any] = {k: dict(v) for k, v in running.items()}

        for ce in ev.courses:
            for esr in ce.external_results:
                stats = updated.get(esr.source, {"jours": 0, "top1_ok": 0, "top3_sum": 0})
                stats["jours"] += 1
                if esr.top1_correct:
                    stats["top1_ok"] += 1
                stats["top3_sum"] += esr.top3_score
                updated[esr.source] = stats

        return updated

    # ── Rapport soir ──────────────────────────────────────────

    def _build_evening_report(
        self, ev: DayEvaluation, running_external: Optional[dict[str, Any]] = None
    ) -> str:
        """Construit le message Telegram du rapport soir."""
        seuils = config.get("evaluation.seuils", {})
        t_min = float(seuils.get("top1_minimum", 0.25))
        t_bon = float(seuils.get("top1_bon", 0.35))
        t_exc = float(seuils.get("top1_excellent", 0.45))

        if ev.running_top1 >= t_exc:
            tendance = "🌟 EXCELLENT"
        elif ev.running_top1 >= t_bon:
            tendance = "✅ BON"
        elif ev.running_top1 >= t_min:
            tendance = "📊 ACCEPTABLE"
        else:
            tendance = "⚠️ À AMÉLIORER"

        lonab_section = ""
        lonab_ev = next((c for c in ev.courses if c.is_lonab), None)
        if lonab_ev:
            lonab_icon = "✅" if lonab_ev.top1_correct else "❌"
            lonab_section = (
                f"\n⭐ <b>Course LONAB :</b>\n"
                f"  Prédit N°{lonab_ev.predicted_winner} → "
                f"{lonab_icon} {'CORRECT' if lonab_ev.top1_correct else f'Réel : N°{lonab_ev.official_winner}'}\n"
                f"  Top3 : {lonab_ev.top3_score}/3 corrects\n"
            )

        nb = len(ev.courses)
        top1_ok = sum(1 for c in ev.courses if c.top1_correct)
        top3_total = sum(c.top3_score for c in ev.courses)

        msg = (
            f"📊 <b>ÉVALUATION J{ev.day_number}/30</b> — {ev.date_str}\n"
            f"━━━━━━━━━━━━━━━━━━━━━\n"
            f"✅ <b>RÉSULTATS OFFICIELS</b>\n"
            f"{lonab_section}"
            f"\n📌 Toutes courses ({nb}) :\n"
            f"  Top1 correct : <b>{top1_ok}/{nb}</b> ({ev.score_top1_jour:.1%})\n"
            f"  Top3 correct : <b>{top3_total}/{nb*3}</b> ({ev.score_top3_jour:.1%})\n"
            f"\n━━━━━━━━━━━━━━━━━━━━━\n"
            f"📈 <b>SCORE DU JOUR</b>\n"
            f"  Top1 : {ev.score_top1_jour:.1%} | Top3 : {ev.score_top3_jour:.1%}\n"
            f"\n🎯 <b>SCORE CUMULÉ J{ev.day_number}/30</b>\n"
            f"  Top1 global : <b>{ev.running_top1:.1%}</b>\n"
            f"  Top3 global : <b>{ev.running_top3:.1%}</b>\n"
            f"  Tendance : {tendance}\n"
        )

        ext_section = self._build_external_section(ev, running_external or {})
        if ext_section:
            msg += ext_section

        if ev.day_number >= 30:
            verdict = (
                "🌟 EXCELLENT — Système validé" if ev.running_top1 >= t_exc
                else "✅ BON — Ouvrir au marché" if ev.running_top1 >= t_bon
                else "📊 ACCEPTABLE — Continuer le test" if ev.running_top1 >= t_min
                else "❌ INSUFFISANT — Ajuster les poids"
            )
            msg += (
                f"\n{'═'*25}\n"
                f"🏁 <b>BILAN FINAL 30 JOURS</b>\n"
                f"  {verdict}\n"
                f"  Top1 ≥ {t_min:.0%} (min) : {'✅' if ev.running_top1 >= t_min else '❌'}\n"
                f"  Top1 ≥ {t_bon:.0%} (bon) : {'✅' if ev.running_top1 >= t_bon else '❌'}\n"
                f"  Top1 ≥ {t_exc:.0%} (excellent) : {'✅' if ev.running_top1 >= t_exc else '❌'}\n"
            )

        msg += (
            "\n━━━━━━━━━━━━━━━━━━━━━\n"
            "⚠️ <i>HYPERION est un outil d'analyse statistique. "
            "Les paris comportent des risques financiers.</i>"
        )
        return msg

    def _build_external_section(
        self, ev: DayEvaluation, running_external: dict[str, Any]
    ) -> str:
        """Section du rapport soir listant le résultat de chaque source externe."""
        all_results: list[ExternalSourceResult] = [
            esr for ce in ev.courses for esr in ce.external_results
        ]
        if not all_results:
            return ""

        lines = [
            "\n━━━━━━━━━━━━━━━━━━━━━",
            "🌐 <b>SOURCES EXTERNES — DU JOUR</b>",
        ]
        for esr in sorted(all_results, key=lambda e: e.source):
            icon = "✅" if esr.top1_correct else ("❌" if esr.top1_correct is False else "❓")
            cumul = running_external.get(esr.source)
            cumul_str = ""
            if cumul and cumul.get("jours", 0) > 0:
                pct = cumul["top1_ok"] / cumul["jours"]
                cumul_str = f" | cumulé {pct:.0%} top1 sur {cumul['jours']}j"
            src_esc = html.escape(str(esr.source), quote=False)
            lines.append(
                f"• <b>{src_esc}</b> : {icon} "
                f"prédit N°{esr.predicted_winner} — top3 {esr.top3_score}/3{cumul_str}"
            )

        return "\n".join(lines) + "\n"

    def _eval_to_dict(self, ce: CourseEvaluation) -> dict:
        return {
            "course_id": ce.course_id,
            "is_lonab": ce.is_lonab,
            "predicted_winner": ce.predicted_winner,
            "official_winner": ce.official_winner,
            "top1_correct": ce.top1_correct,
            "top3_score": ce.top3_score,
            "external_results": [
                {
                    "source": esr.source,
                    "predicted_winner": esr.predicted_winner,
                    "top1_correct": esr.top1_correct,
                    "top3_score": esr.top3_score,
                }
                for esr in ce.external_results
            ],
        }
