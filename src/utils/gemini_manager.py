"""
Hyperion V10 — GeminiManager : rotation automatique de 2 clés Gemini.
Utilise le nouveau SDK google-genai (GA depuis mai 2025).

SDK : pip install google-genai
Import : from google import genai
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, List

from .config import config
from .logger import log_warning, log_error, logger


# Seuil au-dessous duquel un PDF est transmis inline (Part.from_bytes) plutôt
# que via Files API : évite 2 appels réseau supplémentaires et empêche toute
# erreur 403 lors d'une rotation de clé API entre upload et generate_content.
INLINE_FILE_MAX_BYTES = 15 * 1024 * 1024  # 15 Mo


@dataclass
class GeminiKey:
    """État d'une clé Gemini."""
    key_id: str
    value: str
    calls_today: int = 0
    active: bool = True
    last_error: Optional[str] = None
    last_error_time: float = 0.0


class GeminiManager:
    """
    Gestionnaire de rotation automatique des clés Gemini et cascade de modèles.
    Transparent pour tous les modules — ils appellent call() sans
    connaître la clé active.

    Gère :
    - Initialisation paresseuse des clés (n'échoue pas à l'import si aucune
      clé n'est définie — utile pour AgentH et les tests unitaires)
    - Rotation sur clé 2 si clé 1 épuise son quota (429) pour un modèle donné
    - Cascade automatique sur la liste de modèles (ex: primary → fallback)
    - Reset quotidien automatique
    - Mode template statique si toutes les clés/modèles sont KO

    Utilise le nouveau SDK : from google import genai
    """

    def __init__(self, lazy: bool = False):
        self._keys: list[GeminiKey] = []
        self._current_idx: int = 0
        self._initialized: bool = False
        self._genai = None
        self._genai_types = None
        # Quotas épuisés par paire (key_id, model) pour éviter de désactiver
        # une clé globalement quand seul un modèle précis atteint son quota.
        self._exhausted_pairs: set[tuple[str, str]] = set()

        # Modèle primaire historique (compatibilité)
        self._model_primary: str = config.get("gemini.model_primary", "gemini-2.5-flash")
        self._model_list: List[str] = self._resolve_model_list()

        self._rpm: int = config.get("gemini.rate_limit.requests_per_minute", 8)
        self._max_retries: int = config.get("gemini.rate_limit.max_retries", 3)
        self._retry_after: int = config.get("gemini.rate_limit.retry_after_seconds", 10)
        self._last_call_time: float = 0.0

        if not lazy:
            self._ensure_initialized()

    def _resolve_model_list(self) -> List[str]:
        """Construit la liste ordonnée et dédupliquée des modèles à tester."""
        env_list = os.environ.get("GEMINI_MODEL_LIST")
        cfg_list = config.get("gemini.model_list")
        models: List[str] = []

        if env_list:
            models = [m.strip() for m in env_list.split(",") if m.strip()]
        elif cfg_list:
            if isinstance(cfg_list, str):
                models = [m.strip() for m in cfg_list.split(",") if m.strip()]
            elif isinstance(cfg_list, list):
                models = [m.strip() for m in cfg_list if isinstance(m, str) and m.strip()]

        if not models:
            models = [self._model_primary]

        fallback = config.get("gemini.model_fallback")
        if isinstance(fallback, str) and fallback.strip() and fallback.strip() not in models:
            models.append(fallback.strip())

        # Déduplication en préservant l'ordre
        deduped: List[str] = []
        for m in models:
            if m not in deduped:
                deduped.append(m)
        return deduped

    def _ensure_initialized(self) -> None:
        """Charge les clés d'environnement et le SDK google-genai à la demande."""
        if self._initialized:
            return

        key1 = os.environ.get("GEMINI_API_KEY_1") or os.environ.get("GEMINI_API_KEY")
        key2 = os.environ.get("GEMINI_API_KEY_2")

        self._keys = []
        if key1:
            self._keys.append(GeminiKey(key_id="KEY1", value=key1))
        if key2 and key2 != key1:
            self._keys.append(GeminiKey(key_id="KEY2", value=key2))

        if not self._keys:
            raise ValueError(
                "Aucune clé Gemini trouvée. "
                "Définissez GEMINI_API_KEY_1 (et optionnellement GEMINI_API_KEY_2)."
            )

        try:
            from google import genai
            from google.genai import types as genai_types
            self._genai = genai
            self._genai_types = genai_types
        except ImportError:
            raise ImportError(
                "Le nouveau SDK Google GenAI n'est pas installé. "
                "Exécutez : pip install google-genai"
            )

        self._model_list = self._resolve_model_list()
        self._initialized = True
        logger.info(
            f"✅ GeminiManager initialisé — {len(self._keys)} clé(s) — modèles: {self._model_list}"
        )

    # ── Propriétés ────────────────────────────────────────────

    @property
    def _current_key(self) -> GeminiKey:
        self._ensure_initialized()
        return self._keys[self._current_idx]

    @property
    def quota_status(self) -> dict:
        """Résumé du statut quota pour le rapport santé."""
        return {
            k.key_id: {
                "calls_today": k.calls_today,
                "active": k.active,
                "last_error": k.last_error,
            }
            for k in self._keys
        }

    # ── Client ────────────────────────────────────────────────

    def _get_client(self, key_value: str):
        """Crée un client genai avec la clé donnée."""
        self._ensure_initialized()
        return self._genai.Client(api_key=key_value)

    # ── Construction liste modèles candidates ─────────────────

    def _build_candidate_models(self, model: Optional[str]) -> List[str]:
        """
        Retourne la liste des modèles à essayer en cascade.
        Si `model` est précisé, il est testé en premier suivi des autres
        modèles configurés en fallback (ne court-circuite plus la cascade).
        """
        if model:
            return [model] + [m for m in self._model_list if m != model]
        return list(self._model_list)

    # ── Appel principal ───────────────────────────────────────

    def call(
        self,
        prompt: Any,
        model: Optional[str] = None,
        temperature: float = 0.4,
        max_output_tokens: int = 2000,
        extra_contents: Optional[list] = None,
        use_search: bool = False,
    ) -> Optional[str]:
        """
        Appelle Gemini avec rotation automatique de clés et cascade de modèles.

        Args:
            prompt: Texte du prompt (str) ou contenu Gemini
            model: Modèle prioritaire (défaut : model_list de config.yaml)
            temperature: Température
            max_output_tokens: Tokens max
            extra_contents: Contenus supplémentaires (ex: Part inline ou fichier uploadé)
            use_search: Active Google Search grounding

        Returns:
            Texte de la réponse ou None si échec complet
        """
        self._ensure_initialized()
        candidate_models = self._build_candidate_models(model)

        for target_model in candidate_models:
            logger.info(f"🔄 Tentative d'appel avec le modèle '{target_model}'")

            max_attempts = max(1, self._max_retries * len(self._keys))
            non_quota_errors = 0

            for attempt in range(max_attempts):
                key = self._select_key_for_model(target_model)
                if key is None:
                    log_warning(
                        f"[GeminiManager] Toutes les clés épuisées pour '{target_model}' "
                        "— passage au modèle suivant"
                    )
                    break

                try:
                    self._rate_limit_wait()
                    result = self._do_call(
                        key=key,
                        prompt=prompt,
                        model=target_model,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        extra_contents=extra_contents,
                        use_search=use_search,
                    )
                    key.calls_today += 1
                    self._last_call_time = time.time()
                    return result

                except Exception as e:
                    err_str = str(e)
                    err_lower = err_str.lower()
                    is_quota = (
                        "429" in err_str
                        or "resource_exhausted" in err_lower
                        or "quota" in err_lower
                    )
                    is_unavailable = "503" in err_str or "unavailable" in err_lower
                    is_not_found = (
                        "404" in err_str
                        or "no longer available" in err_lower
                        or "not found" in err_lower
                        or "not_found" in err_lower
                    )

                    if is_quota:
                        log_warning(
                            f"[GeminiManager] Quota épuisé sur {key.key_id} pour '{target_model}'"
                        )
                        self._exhausted_pairs.add((key.key_id, target_model))
                        key.last_error = f"QUOTA_EXHAUSTED ({target_model})"
                        key.last_error_time = time.time()
                        # Si toutes les paires de cette clé sur tous les modèles sont épuisées
                        if all((key.key_id, m) in self._exhausted_pairs for m in candidate_models):
                            key.active = False

                        if not self._switch_key_for_model(target_model, "Quota épuisé"):
                            log_warning(
                                f"[GeminiManager] Toutes les clés épuisées pour '{target_model}'"
                            )
                            break

                    elif is_not_found:
                        log_warning(
                            f"[GeminiManager] Modèle '{target_model}' non disponible (404). "
                            "Passage au modèle suivant."
                        )
                        break

                    elif is_unavailable:
                        wait = self._retry_after * (attempt + 1)
                        log_warning(f"[GeminiManager] Service indisponible (503), attente {wait}s")
                        time.sleep(wait)

                    else:
                        non_quota_errors += 1
                        log_error(f"[GeminiManager] Erreur inattendue ({key.key_id}) : {e}")
                        if non_quota_errors < self._max_retries:
                            time.sleep(self._retry_after)
                            continue
                        log_warning(
                            f"[GeminiManager] Abandon du modèle '{target_model}' "
                            "après erreurs inattendues; essai modèle suivant"
                        )
                        break

            logger.info(f"→ Modèle '{target_model}' épuisé ou indisponible, essai modèle suivant")

        log_error("[GeminiManager] Appel échoué — aucun modèle utilisable trouvé")
        return None

    def _do_call(
        self,
        key: GeminiKey,
        prompt: Any,
        model: str,
        temperature: float,
        max_output_tokens: int,
        extra_contents: Optional[list],
        use_search: bool,
    ) -> str:
        """Effectue l'appel Gemini réel avec le nouveau SDK."""
        client = self._get_client(key.value)

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if use_search:
            config_kwargs["tools"] = [
                self._genai_types.Tool(google_search=self._genai_types.GoogleSearch())
            ]

        generation_config = self._genai_types.GenerateContentConfig(**config_kwargs)

        if extra_contents:
            contents = list(extra_contents) + [prompt]
        else:
            contents = prompt

        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=generation_config,
        )

        text = self._extract_text(response)
        if not text:
            raise ValueError("Réponse Gemini vide ou sans texte")
        return text

    def _extract_text(self, response) -> Optional[str]:
        """Extrait le texte d'une réponse Gemini de manière robuste."""
        try:
            if response.text and response.text.strip():
                return response.text.strip()
        except Exception:
            pass

        try:
            for candidate in (response.candidates or []):
                content = getattr(candidate, "content", None)
                if not content:
                    continue
                parts_text = []
                for part in (getattr(content, "parts", None) or []):
                    t = getattr(part, "text", None)
                    if t and t.strip():
                        parts_text.append(t.strip())
                if parts_text:
                    return "\n".join(parts_text)
        except Exception:
            pass

        return None

    # ── Préparation / Upload fichier ───────────────────────────

    def make_file_part(self, file_path: str, mime_type: str = "application/pdf"):
        """
        Prépare un contenu fichier pour Gemini.
        - Si taille <= INLINE_FILE_MAX_BYTES (15 Mo) : retourne un Part inline
          indépendant de la clé API (compatible rotation KEY1 → KEY2, 0 appel
          Files API supplémentaire).
        - Sinon : délègue à upload_file().

        Returns:
            Tuple (content_obj, is_uploaded_remote)
        """
        self._ensure_initialized()
        path = Path(file_path)
        size = path.stat().st_size
        if size <= INLINE_FILE_MAX_BYTES and hasattr(self._genai_types, "Part"):
            data = path.read_bytes()
            part = self._genai_types.Part.from_bytes(data=data, mime_type=mime_type)
            return part, False

        uploaded = self.upload_file(file_path, mime_type=mime_type)
        return uploaded, True

    def upload_file(self, file_path: str, mime_type: str = "application/pdf"):
        """
        Upload un fichier vers Gemini Files API avec rotation de clés en cas de 429.

        Returns:
            Objet fichier uploadé (à passer dans extra_contents)
        """
        self._ensure_initialized()
        last_exc: Optional[Exception] = None

        for _ in range(len(self._keys)):
            key = self._current_key
            client = self._get_client(key.value)
            try:
                self._rate_limit_wait()
                with open(file_path, "rb") as f:
                    uploaded = client.files.upload(
                        file=f,
                        config=self._genai_types.UploadFileConfig(mime_type=mime_type),
                    )

                max_wait = 60
                waited = 0
                while getattr(uploaded, "state", None) and uploaded.state.name == "PROCESSING":
                    time.sleep(2)
                    waited += 2
                    uploaded = client.files.get(name=uploaded.name)
                    if waited > max_wait:
                        raise TimeoutError(f"PDF toujours en traitement après {max_wait}s")

                if getattr(uploaded, "state", None) and uploaded.state.name == "FAILED":
                    raise RuntimeError("Traitement PDF échoué par Gemini Files API")

                self._last_call_time = time.time()
                key.calls_today += 1
                return uploaded

            except Exception as e:
                last_exc = e
                err_lower = str(e).lower()
                if "429" in err_lower or "resource_exhausted" in err_lower or "quota" in err_lower:
                    log_warning(f"[GeminiManager] Upload quota épuisé sur {key.key_id}")
                    if self._switch_key("Quota upload épuisé"):
                        continue
                raise

        if last_exc:
            raise last_exc
        raise RuntimeError("Aucune clé disponible pour upload_file")

    def delete_file(self, uploaded_file) -> None:
        """Supprime un fichier uploadé pour libérer le quota Files API."""
        try:
            if not getattr(uploaded_file, "name", None):
                return
            key = self._current_key
            client = self._get_client(key.value)
            client.files.delete(name=uploaded_file.name)
        except Exception:
            pass  # Non critique

    # ── Rotation clés ─────────────────────────────────────────

    def _select_key_for_model(self, model: str) -> Optional[GeminiKey]:
        """Retourne une clé active non épuisée pour ce modèle, ou None."""
        key = self._keys[self._current_idx]
        if key.active and (key.key_id, model) not in self._exhausted_pairs:
            return key
        if self._switch_key_for_model(model, "Sélection clé disponible"):
            return self._keys[self._current_idx]
        return None

    def _switch_key_for_model(self, model: str, reason: str) -> bool:
        """Bascule sur la prochaine clé active et non épuisée pour `model`."""
        prev_id = self._keys[self._current_idx].key_id
        start = self._current_idx

        for i in range(1, len(self._keys) + 1):
            next_idx = (start + i) % len(self._keys)
            cand = self._keys[next_idx]
            if cand.active and (cand.key_id, model) not in self._exhausted_pairs:
                self._current_idx = next_idx
                if cand.key_id != prev_id:
                    logger.info(
                        f"🔄 [GeminiManager] Rotation : {prev_id} → {cand.key_id} ({reason})"
                    )
                return True

        return False

    def _switch_key(self, reason: str) -> bool:
        """
        Bascule sur la prochaine clé active.

        Returns:
            True si une clé active a été trouvée, False si toutes épuisées
        """
        prev_id = self._keys[self._current_idx].key_id
        start = self._current_idx

        for i in range(1, len(self._keys) + 1):
            next_idx = (start + i) % len(self._keys)
            if self._keys[next_idx].active:
                self._current_idx = next_idx
                logger.info(
                    f"🔄 [GeminiManager] Rotation : {prev_id} → {self._keys[next_idx].key_id} ({reason})"
                )
                return True

        return False  # Toutes les clés KO

    def reset_daily_quota(self) -> None:
        """Réinitialise les compteurs quotidiens (à appeler à minuit)."""
        self._exhausted_pairs.clear()
        for key in self._keys:
            key.calls_today = 0
            key.active = True
            key.last_error = None
        logger.info("🔄 [GeminiManager] Quota journalier réinitialisé")

    # ── Rate limiting ──────────────────────────────────────────

    def _rate_limit_wait(self) -> None:
        """Attend si nécessaire pour respecter les RPM."""
        if self._rpm <= 0 or self._last_call_time <= 0:
            return
        min_interval = 60.0 / self._rpm
        elapsed = time.time() - self._last_call_time
        if elapsed < min_interval:
            wait = min_interval - elapsed
            logger.debug(f"[GeminiManager] Rate limit : attente {wait:.1f}s")
            time.sleep(wait)


# Instance globale unique (initialisation paresseuse pour ne pas bloquer
# les modules qui ne nécessitent pas Gemini, comme AgentH ou les tests).
gemini_manager = GeminiManager(lazy=True)
