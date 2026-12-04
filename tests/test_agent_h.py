"""Tests unitaires et d'intégration pour AgentH et evening_eval."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.evaluation.agent_h import AgentH
from src.storage.firebase_manager import FirebaseManager


SAMPLE_PROGRAMME = {
    "programme": {
        "reunions": [
            {
                "numOfficiel": 1,
                "hippodrome": {
                    "code": "DEA",
                    "libelleCourt": "DEAUVILLE",
                    "libelleLong": "HIPPODROME DE DEAUVILLE",
                },
                "courses": [
                    {
                        "numReunion": 1,
                        "numOrdre": 1,
                        "libelle": "PRIX DU MANOIR DE LA SALAMANDRE",
                        "libelleCourt": "MANOIR SALAMANDRE",
                        "ordreArrivee": [[7], [10], [3], [8], [2]],
                        "paris": [{"typePari": "E_QUINTE_PLUS"}],
                    },
                    {
                        "numReunion": 1,
                        "numOrdre": 3,
                        "libelle": "PRIX DE BAYEUX",
                        "libelleCourt": "BAYEUX",
                        "ordreArrivee": [[4], [1], [9]],
                        "paris": [{"typePari": "E_SIMPLE_GAGNANT"}],
                    },
                ],
            },
            {
                "numOfficiel": 4,  # volontairement != index 2
                "hippodrome": {
                    "code": "CLA",
                    "libelleCourt": "CLAIREFONTAINE",
                    "libelleLong": "HIPPODROME DE CLAIREFONTAINE",
                },
                "courses": [
                    {
                        "numReunion": 4,
                        "numOrdre": 5,
                        "libelle": "PRIX DE LA COTE DE NACRE",
                        "libelleCourt": "COTE DE NACRE",
                        "paris": [{"typePari": "E_QUINTE_PLUS"}],
                    }
                ],
            },
            {
                "numOfficiel": 5,
                "hippodrome": {
                    "code": "BDX",
                    "libelleCourt": "BORDEAUX LE BOUSCAT",
                    "libelleLong": "HIPPODROME DE BORDEAUX LE BOUSCAT",
                },
                "courses": [
                    {
                        "numReunion": 5,
                        "numOrdre": 2,
                        "libelle": "GRAND PRIX DE L'HIPPODROME DU BOUSCAT",
                        "libelleCourt": "GP DU BOUSCAT",
                        "paris": [],
                    }
                ],
            },
            {
                "numOfficiel": 6,
                "hippodrome": {
                    "code": "AUT",
                    "libelleCourt": "AUTEUIL",
                    "libelleLong": "HIPPODROME D'AUTEUIL",
                },
                "courses": [
                    {
                        "numReunion": 6,
                        "numOrdre": 1,
                        "libelle": "PRIX DE LA PREMIERE COURSE",
                        "libelleCourt": "PREMIERE",
                        "paris": [],
                    },
                    {
                        "numReunion": 6,
                        "numOrdre": 6,
                        "libelle": "PRIX LA HAYE JOUSSELIN",
                        "libelleCourt": "LA HAYE JOUSSELIN",
                        "paris": [{"typePari": "QUINTE_PLUS"}],
                    },
                ],
            },
        ]
    }
}


def test_agent_h_init_without_gemini_key(monkeypatch):
    """AgentH ne doit pas dépendre de GEMINI_API_KEY_1 à l'import ou l'init."""
    monkeypatch.delenv("GEMINI_API_KEY_1", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    agent = AgentH()
    assert agent is not None


def test_resolve_target_date_cron_rollover():
    """Un cron soir retardé après minuit UTC (< 12h UTC) cible la veille."""
    delayed = datetime(2026, 11, 19, 1, 46, tzinfo=timezone.utc)
    assert AgentH.resolve_target_date(None, now_utc=delayed) == "2026-11-18"

    normal = datetime(2026, 11, 19, 20, 15, tzinfo=timezone.utc)
    assert AgentH.resolve_target_date(None, now_utc=normal) == "2026-11-19"

    # Date explicite toujours respectée
    assert AgentH.resolve_target_date("2026-11-10", now_utc=delayed) == "2026-11-10"


def test_locate_deauville_la_touques_and_clairefontaine():
    """Résout DEAUVILLE-LA TOUQUES, DEAUVILLE-CLAIREFONTAINE et BORDEAUX-LE BOUSCAT."""
    agent = AgentH()
    reunions = SAMPLE_PROGRAMME["programme"]["reunions"]

    # Cas réel du 2026-12-02 (échouait systématiquement avant fix)
    m1 = agent._locate_course(
        reunions,
        hippodrome="DEAUVILLE-LA TOUQUES",
        course_id="PRIX DU MANOIR DE LA SALAMANDRE",
        num_course=1,
        num_reunion=None,
    )
    assert m1 is not None
    assert (m1[0], m1[1]) == (1, 1)

    # Cas DEAUVILLE-CLAIREFONTAINE même quand Deauville court le même jour
    m2 = agent._locate_course(
        reunions,
        hippodrome="DEAUVILLE-CLAIREFONTAINE",
        course_id="PRIX INCONNU",
        num_course=5,
        num_reunion=None,
    )
    assert m2 is not None
    assert (m2[0], m2[1]) == (4, 5)  # numOfficiel=4 (pas index 2!)

    # Cas BORDEAUX-LE BOUSCAT (tiret vs espace) + numOfficiel=5
    m3 = agent._locate_course(
        reunions,
        hippodrome="BORDEAUX-LE BOUSCAT",
        course_id="GRAND PRIX DE L'HIPPODROME DU BOUSCAT",
        num_course=2,
        num_reunion=None,
    )
    assert m3 is not None
    assert (m3[0], m3[1]) == (5, 2)


def test_locate_non_c1_course_does_not_default_to_r1c1():
    """PRIX LA HAYE JOUSSELIN (C6) ne doit plus être comparé à C1."""
    agent = AgentH()
    reunions = SAMPLE_PROGRAMME["programme"]["reunions"]

    # Même sans num_course, le matching par nom + Quinté+ trouve R6C6
    m = agent._locate_course(
        reunions,
        hippodrome="AUTEUIL",
        course_id="PRIX LA HAYE JOUSSELIN",
        num_course=6,
        num_reunion=None,
    )
    assert m is not None
    assert (m[0], m[1]) == (6, 6)

    # Sans nom de course ni num_course, détecte le Quinté+ en C6
    m_quinte = agent._locate_course(
        reunions,
        hippodrome="AUTEUIL",
        course_id="",
        num_course=None,
        num_reunion=None,
    )
    assert m_quinte is not None
    assert (m_quinte[0], m_quinte[1]) == (6, 6)


def test_extract_ordre_arrivee_programme_fallback_and_dead_heat():
    """Fallback ordreArrivee programme gère listes imbriquées et ex-aequo."""
    assert AgentH._extract_ordre_arrivee_programme(
        {"ordreArrivee": [[7], [10, 3], [8], [2]]}
    ) == [7, 10, 3, 8, 2]
    assert AgentH._extract_ordre_arrivee_programme(
        {"ordreArrivee": [5, 1, 9]}
    ) == [5, 1, 9]
    assert AgentH._extract_ordre_arrivee_programme({}) == []


def test_run_evening_pipeline_full_and_idempotent(tmp_path):
    """Pipeline soir complet : évalue, sauvegarde résultats/scores, et est idempotent."""
    agent = AgentH()
    agent.firebase._backup_dir = tmp_path
    agent.telegram.enabled = False

    # Sauvegarder une prédiction réaliste (2026-12-02)
    agent.firebase.save_prediction(
        date_str="2026-12-02",
        course_id="PRIX DU MANOIR DE LA SALAMANDRE",
        top5_final=[
            {"numero": 7, "nom": "FAST RAAJ", "meta_score": 0.85, "win_prob": 0.40, "robuste": True},
            {"numero": 10, "nom": "EAST GREY", "meta_score": 0.70, "win_prob": 0.25, "robuste": False},
            {"numero": 3, "nom": "MORPHEWAN", "meta_score": 0.55, "win_prob": 0.15, "robuste": False},
        ],
        hades_result={"niveau_global": "green"},
        ev_kelly_data={"nb_value_bets": 1},
        course_info={
            "hippodrome": "DEAUVILLE-LA TOUQUES",
            "numero_reunion": None,
            "numero_course": 1,
            "is_lonab": True,
        },
        external_aggregation={
            "sources_detail": [{"source": "Turfoo", "top5": [7, 3, 2, 10, 8]}],
            "consensus_externe": [7, 3, 2],
        },
    )

    participants_resp = {
        "participants": [
            {"numPmu": 7, "nom": "FAST RAAJ", "ordreArrivee": 1},
            {"numPmu": 10, "nom": "EAST GREY", "ordreArrivee": 2},
            {"numPmu": 3, "nom": "MORPHEWAN", "ordreArrivee": 3},
            {"numPmu": 8, "nom": "OLYMPIC GOAL", "ordreArrivee": 4},
        ]
    }

    def fake_fetch(url):
        if "/participants" in url:
            assert "/R1/C1/participants" in url
            return participants_resp
        return SAMPLE_PROGRAMME

    with patch.object(agent, "_fetch_json", side_effect=fake_fetch):
        ok1 = agent.run_evening_pipeline(date_str="2026-12-02")
        assert ok1 is True

        scores = agent.firebase.load_running_scores()
        assert scores["days_evaluated"] == 1
        assert scores["running_top1"] == 1.0
        assert scores["running_top3"] == 1.0

        ext_scores = agent.firebase.load_running_external_scores()
        assert ext_scores["Turfoo"]["jours"] == 1
        assert ext_scores["Turfoo"]["top1_ok"] == 1
        assert ext_scores["Turfoo"]["top3_sum"] == 2  # {7, 3, 2} & {7, 10, 3} = {7, 3}

        # Résultat brut bien sauvegardé
        saved_res = agent.firebase.load_results("2026-12-02")
        assert len(saved_res) == 1

        # 2ème appel sans force=True : idempotent, ne double-compte pas !
        ok2 = agent.run_evening_pipeline(date_str="2026-12-02")
        assert ok2 is True
        assert agent.firebase.load_running_scores()["days_evaluated"] == 1


def test_run_evening_pipeline_no_predictions_returns_true(tmp_path):
    """Absence de prédiction (jour sans course LONAB) → sortie propre True."""
    agent = AgentH()
    agent.firebase._backup_dir = tmp_path
    agent.telegram.enabled = False

    assert agent.run_evening_pipeline(date_str="2026-12-03") is True


def test_run_evening_pipeline_pmu_unavailable_returns_false(tmp_path):
    """Prédiction présente mais API PMU inaccessible → échec réel False."""
    agent = AgentH()
    agent.firebase._backup_dir = tmp_path
    agent.telegram.enabled = False

    agent.firebase.save_prediction(
        date_str="2026-12-02",
        course_id="PRIX DU MANOIR DE LA SALAMANDRE",
        top5_final=[{"numero": 7, "nom": "FAST RAAJ", "meta_score": 0.8, "win_prob": 0.4, "robuste": True}],
        hades_result={"niveau_global": "green"},
        ev_kelly_data={"nb_value_bets": 0},
        course_info={"hippodrome": "DEAUVILLE-LA TOUQUES", "numero_course": 1, "is_lonab": True},
    )

    with patch.object(agent, "_fetch_json", return_value=None), patch("time.sleep"):
        assert agent.run_evening_pipeline(date_str="2026-12-02") is False
