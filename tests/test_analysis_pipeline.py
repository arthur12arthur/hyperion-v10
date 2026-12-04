"""Tests unitaires pour les modules d'analyse, consensus, HADES et EV/Kelly."""

import json
from pathlib import Path

import pytest

from src.analysis.base_scorer import BaseScorer
from src.analysis.consensus import ExternalConsensusBuilder, InternalConsensusBuilder, MetaFusion
from src.analysis.data_filter import DataFilter, _parse_forme
from src.analysis.hades import HADESDetector
from src.analysis.monte_carlo import MonteCarloSimulator
from src.financial.ev_kelly import EVKellyCalculator


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("4.5.4.3.6", [4, 5, 4, 3, 6]),
        ("0.0.1.A.1", [11, 11, 1, 99, 1]),
        ("0..0.3.3", [11, 11, 3, 3]),
        ("3.D.2.1.1", [3, 99, 2, 1, 1]),
        ("0.1.4.0.T", [11, 1, 4, 11, 99]),
        ("0090D", [11, 11, 9, 11, 99]),
        ("6D34D", [6, 99, 3, 4, 99]),
        ("42111", [4, 2, 1, 1, 1]),
        ("1p5p1p1p7p", [1, 5, 1, 1, 7]),
        ("0p0p2p7p5p", [11, 11, 2, 7, 5]),
        ("1aDa2m3p", [1, 99, 2, 3]),
        ("(25)1p2p3p", [1, 2, 3]),
        ("N.P.", []),
        ("", []),
    ],
)
def test_parse_forme_all_real_formats(raw, expected):
    assert _parse_forme(raw) == expected


def test_data_filter_handles_strings_and_catastrophic_form():
    df = DataFilter()
    chevaux = [
        {"numero": 1, "nom": "BON", "forme": "1.2.1.3.2", "gains_totaux": 150000, "cote": "3.5"},
        {"numero": 2, "nom": "CATASTROPHIQUE", "forme": "0.0.0.0.0", "gains_totaux": 2000, "cote": "80.0"},
        {"numero": 3, "nom": "MOYEN1", "forme": "4.5.3.2.6", "gains_totaux": 50000, "cote": 6.0},
        {"numero": 4, "nom": "MOYEN2", "forme": "3.4.5.2.4", "gains_totaux": 60000, "cote": 8.0},
        {"numero": 5, "nom": "MOYEN3", "forme": "2.6.4.5.3", "gains_totaux": 70000, "cote": 10.0},
        {"numero": 6, "nom": "MOYEN4", "forme": "5.3.2.4.6", "gains_totaux": 80000, "cote": 12.0},
    ]
    retenus, elimines = df.filter_chevaux(chevaux)
    assert len(retenus) == 5
    assert len(elimines) == 1
    assert elimines[0]["cheval"]["nom"] == "CATASTROPHIQUE"


def test_base_scorer_differentiates_dot_separated_form():
    scorer = BaseScorer()
    course = {"distance": "1900m", "terrain": "PSF"}
    ch_good = {"numero": 1, "nom": "STAR", "forme": "1.1.2.1.1", "gains_totaux": 100000, "cote": 5.0, "age": 5, "poids": 58.0}
    ch_bad = {"numero": 2, "nom": "SLOW", "forme": "0.0.9.0.D", "gains_totaux": 100000, "cote": 5.0, "age": 5, "poids": 58.0}
    scored = scorer.score_chevaux([ch_bad, ch_good], course)
    assert scored[0]["nom"] == "STAR"
    assert scored[0]["score_forme"] > scored[1]["score_forme"] + 5.0


def test_monte_carlo_deterministic_and_independent_seeds():
    mc = MonteCarloSimulator()
    chevaux = [
        {"numero": i, "nom": f"H{i}", "score_global": 8.5 - i * 0.4}
        for i in range(1, 9)
    ]
    r1 = mc.simulate(chevaux, course_id="TEST_RACE_1")
    r2 = mc.simulate(chevaux, course_id="TEST_RACE_1")

    assert [c["numero"] for c in r1["consensus"]] == [c["numero"] for c in r2["consensus"]]
    assert r1["statistiques"][1]["win_prob"] == r2["statistiques"][1]["win_prob"]
    total_win_prob = sum(st["win_prob"] for st in r1["statistiques"].values())
    assert abs(total_win_prob - 1.0) < 0.01


def test_meta_fusion_no_external_preserves_robustness_and_never_injects_placeholder():
    mf = MetaFusion()
    consensus_mc = [
        {"numero": 7, "nom": "FAST RAAJ", "confiance_mc": 0.92, "win_prob": 0.45},
        {"numero": 10, "nom": "EAST GREY", "confiance_mc": 0.81, "win_prob": 0.25},
        {"numero": 3, "nom": "MORPHEWAN", "confiance_mc": 0.65, "win_prob": 0.15},
        {"numero": 8, "nom": "OLYMPIC GOAL", "confiance_mc": 0.40, "win_prob": 0.10},
        {"numero": 2, "nom": "QUIET KING", "confiance_mc": 0.20, "win_prob": 0.05},
    ]
    mc_stats = {
        **{c["numero"]: c for c in consensus_mc},
        12: {"numero": 12, "nom": "OUTSIDER TWELVE", "confiance_mc": 0.15, "win_prob": 0.02},
    }

    # Sans sources externes : meta_score = score_mc (pas divisé par ~2), robuste=True possible !
    top5_no_ext = mf.fuse(
        consensus_mc=consensus_mc,
        consensus_borda=[7, 10, 3, 8, 12],
        external_aggregation={},
        simulations=[],
        mc_statistiques=mc_stats,
    )
    assert top5_no_ext[0]["numero"] == 7
    assert top5_no_ext[0]["meta_score"] == 0.92
    assert top5_no_ext[0]["robuste"] is True

    # Avec source externe citant un cheval #16 absent du consensus interne :
    # ne doit JAMAIS l'injecter comme "Cheval 16" ni renverser l'ordre interne !
    ext = {
        "chevaux_stats": {
            16: {"external_frequency": 1.0, "external_score": 1.0},
            10: {"external_frequency": 1.0, "external_score": 0.8},
        },
        "consensus_externe": [16, 10],
    }
    top5_with_ext = mf.fuse(
        consensus_mc=consensus_mc,
        consensus_borda=[7, 10, 3, 8, 2],
        external_aggregation=ext,
        simulations=[],
        mc_statistiques=mc_stats,
    )
    nums = [c["numero"] for c in top5_with_ext]
    assert 16 not in nums
    assert nums[0] == 7  # ordre interne préservé
    assert all(not c["nom"].startswith("Cheval ") for c in top5_with_ext)


def test_ev_kelly_uses_win_prob_not_top3_meta_score():
    calc = EVKellyCalculator()
    # Cheval avec win_prob=0.10 (cote juste 10.0) mais meta_score=0.80 (top3_prob)
    # à cote affichée 4.0 : en vrai c'est EV NÉGATIF (-60%), pas un value bet !
    top5 = [
        {"numero": 1, "nom": "FAUX_VB", "win_prob": 0.10, "meta_score": 0.80, "confiance_mc": 0.80, "cote": 4.0},
        {"numero": 2, "nom": "VRAI_VB", "win_prob": 0.30, "meta_score": 0.60, "confiance_mc": 0.60, "cote": 5.0},
    ]
    res = calc.calculate_all(top5, top5)
    assert res["chevaux"][1]["is_value_bet"] is False
    assert res["chevaux"][1]["ev"] < 0
    assert res["chevaux"][2]["is_value_bet"] is True
    assert res["chevaux"][2]["ev"] > 0
    assert res["value_bets"] == [2]


def test_hades_uses_full_mc_statistiques_and_string_cote():
    hades = HADESDetector()
    chevaux = [
        {"numero": 1, "nom": "FAV", "cote": "2.0"},
        {"numero": 9, "nom": "SIXTH", "cote": "6.5"},
    ]
    consensus_mc = [{"numero": 1, "nom": "FAV", "win_prob": 0.50}]
    mc_stats = {
        1: {"numero": 1, "nom": "FAV", "win_prob": 0.50},
        9: {"numero": 9, "nom": "SIXTH", "win_prob": 0.15},  # > 0.10 donc pas artificiel
    }
    ext = {"chevaux_stats": {9: {"external_frequency": 0.80}}}
    res = hades.analyze(chevaux, consensus_mc, ext, mc_statistiques=mc_stats)
    assert res["niveau_global"] == "green"

    # Si cote s'écarte fortement (>20%), l'écart est bien détecté sans crash format string
    chevaux[1]["cote"] = "4.0"
    res2 = hades.analyze(chevaux, consensus_mc, ext, mc_statistiques=mc_stats)
    assert res2["niveau_global"] == "yellow"
    assert [s["type"] for s in res2["signaux"]] == ["ECART_COTE"]


def test_external_consensus_parse_normalizes_sources_and_dedups():
    builder = ExternalConsensusBuilder()
    raw = '{"sources":[{"nom":"canalturf","top5":[5,5,2,0,-1,"3"]},{"nom":"turf-fr.com","top5":[1,2,3]}]}'
    parsed = builder._parse(raw)
    assert len(parsed) == 2
    assert parsed[0]["source"] == "CanalTurf"
    assert parsed[0]["top5"] == [5, 2, 3]
    assert parsed[1]["source"] == "Turf-fr"


def test_replay_real_production_race_2026_12_02():
    """Rejoue le pipeline d'analyse complet sur les vraies données du 2026-12-02."""
    run_path = Path("backup/pipeline_runs/2026-12-02/run.json")
    assert run_path.exists()
    data = json.load(open(run_path, encoding="utf-8"))
    course = data["results"][0]["course"]

    df = DataFilter()
    retenus, elimines = df.filter_chevaux(course["chevaux"])
    assert len(retenus) >= 5

    scorer = BaseScorer()
    scored = scorer.score_chevaux(retenus, course)
    # Les scores de forme doivent maintenant être variés (pas tous à 5.0!)
    form_scores = {ch["score_forme"] for ch in scored}
    assert len(form_scores) > 3

    mc = MonteCarloSimulator()
    mc_res = mc.simulate(scored, course_id=course["id_course"])

    ic = InternalConsensusBuilder()
    borda = ic.build(scored, course)

    mf = MetaFusion()
    top5 = mf.fuse(
        mc_res["consensus"],
        borda["consensus_borda"],
        {},
        mc_res["simulations"],
        mc_statistiques=mc_res["statistiques"],
    )
    assert len(top5) == 5
    assert all(not ch["nom"].startswith("Cheval ") for ch in top5)
    assert all(ch.get("win_prob") is not None for ch in top5)
