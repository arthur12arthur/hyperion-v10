"""Tests unitaires pour GeminiManager, GeminiExtractor, LONABScraper, FirebaseManager, ReportGenerator et main."""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from main import HyperionV10Pipeline
from src.output.report_generator import ReportGenerator
from src.scraper.gemini_extractor import GeminiExtractor
from src.scraper.lonab_scraper import LONABScraper
from src.storage.firebase_manager import FirebaseManager
from src.utils.gemini_manager import GeminiManager


def test_gemini_manager_lazy_init_does_not_crash_without_keys(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY_1", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_2", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    gm = GeminiManager(lazy=True)
    assert gm.quota_status == {}
    with pytest.raises(ValueError, match="Aucune clé Gemini"):
        gm.call("hello")


def test_gemini_manager_cascades_models_on_404_and_per_model_429(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_1", "key-one")
    monkeypatch.setenv("GEMINI_API_KEY_2", "key-two")

    gm = GeminiManager(lazy=False)
    gm._model_list = ["model-a", "model-b", "model-c"]
    gm._rpm = 0  # pas d'attente en test
    gm._retry_after = 0

    calls = []

    def fake_do_call(key, prompt, model, **kwargs):
        calls.append((key.key_id, model))
        if model == "model-a":
            raise RuntimeError("404 NOT_FOUND: model-a unavailable")
        if model == "model-b":
            raise RuntimeError("429 RESOURCE_EXHAUSTED on model-b")
        return "OK_FROM_MODEL_C"

    with patch.object(gm, "_do_call", side_effect=fake_do_call):
        # Même en passant model="model-a", doit cascader vers model-b puis model-c !
        res = gm.call("test", model="model-a")

    assert res == "OK_FROM_MODEL_C"
    assert ("KEY1", "model-a") in calls
    assert ("KEY1", "model-b") in calls
    assert ("KEY2", "model-b") in calls
    assert any(m == "model-c" for _, m in calls)


def test_gemini_manager_make_file_part_inline_pdf(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_1", "key-one")
    pdf = tmp_path / "prog.pdf"
    pdf.write_bytes(b"%PDF-1.4\n" + b"x" * 2048)

    gm = GeminiManager(lazy=False)
    part, is_remote = gm.make_file_part(str(pdf), mime_type="application/pdf")
    assert is_remote is False
    assert part is not None


def test_gemini_extractor_leaves_model_none_for_cascade_and_coerces_numero(tmp_path):
    pdf = tmp_path / "prog.pdf"
    pdf.write_bytes(b"%PDF-1.4\n" + b"x" * 2048)

    extractor = GeminiExtractor()
    sample_json = """```json
    {
      "course": {"nom": "PRIX TEST", "hippodrome": "DEAUVILLE", "date": "2026-12-04", "nb_partants": 3},
      "partants": [
        {"numero": "1", "nom": "A"},
        {"numero": "2", "nom": "B"},
        {"numero": 3, "nom": "C"}
      ]
    }
    ```"""

    fake_part = object()
    with patch("src.scraper.gemini_extractor.gemini_manager") as mock_gm:
        mock_gm.make_file_part.return_value = (fake_part, False)
        mock_gm.call.return_value = sample_json

        data = extractor.extract_with_fallback(pdf, max_retries=1)

    assert data is not None
    assert [p["numero"] for p in data["partants"]] == [1, 2, 3]
    # Vérifie que model=None est bien passé pour activer toute la cascade
    call_kwargs = mock_gm.call.call_args.kwargs
    assert call_kwargs["model"] is None
    assert call_kwargs["extra_contents"] == [fake_part]
    mock_gm.delete_file.assert_not_called()


def test_lonab_scraper_retries_on_connection_error_and_matches_date_boundaries():
    scraper = LONABScraper()
    scraper.retry_delay = 0
    scraper.retry_attempts = 3

    ok_resp = MagicMock(status_code=200, text="<html>OK</html>")
    with patch(
        "src.scraper.lonab_scraper.requests.get",
        side_effect=[requests.exceptions.ConnectionError("reset"), ok_resp],
    ) as mock_get:
        html = scraper._fetch_index_page()
    assert html == "<html>OK</html>"
    assert mock_get.call_count == 2

    # Date boundary & link text matching
    page_html = """
    <html><body>
      <a href="/files/prog_13-12-2026.pdf">Programme du 13/12/2026</a>
      <a href="/files/programme_jour.pdf">Programme PMUB du 03/12/2026</a>
    </body></html>
    """
    url = scraper._find_pdf_url_for_date(page_html, datetime(2026, 12, 3))
    assert url == "https://lonab.bf/files/programme_jour.pdf"


def test_firebase_manager_sanitizes_slash_in_course_id(tmp_path):
    fb = FirebaseManager()
    fb._backup_dir = tmp_path

    ok = fb.save_prediction(
        date_str="2026-12-04",
        course_id="PRIX 1/2 FINALE / TEST",
        top5_final=[{"numero": 1, "nom": "A", "meta_score": 0.9, "win_prob": 0.5, "robuste": True}],
        hades_result={"niveau_global": "green"},
        ev_kelly_data={"nb_value_bets": 0},
        course_info={"hippodrome": "VINCENNES"},
    )
    assert ok is True
    loaded = fb.load_predictions("2026-12-04")
    assert len(loaded) == 1
    assert fb.has_evaluation("2026-12-04") is False


def test_report_generator_escapes_html_special_chars():
    rg = ReportGenerator()
    course = {
        "id_course": "PRIX V & B <SPECIAL>",
        "hippodrome": "AUTEUIL & CIE",
        "distance": 3600,
        "nb_partants": 12,
    }
    top5 = [
        {
            "numero": 1,
            "nom": "ROCK & ROLL",
            "meta_score": 0.85,
            "win_prob": 0.40,
            "robuste": True,
            "cote": "4.5",
            "jockey": "J. <TEST>",
            "forme": "1.2.1",
        }
    ]
    msgs = rg.build_course_report(
        course=course,
        top5_final=top5,
        hades_result={"niveau_global": "green", "chevaux_suspects": []},
        ev_kelly_data={"chevaux": {}, "value_bets": [], "nb_value_bets": 0},
        elimines=[{"cheval": {"numero": 9, "nom": "A & B"}, "motifs": ["Cote > 50"]}],
        rapport_gemini="Analyse avec <balise> & symbole",
    )
    assert len(msgs) == 7
    assert "PRIX V &amp; B &lt;SPECIAL&gt;" in msgs[0]
    assert "ROCK &amp; ROLL" in msgs[0]
    assert "&lt;balise&gt; &amp; symbole" in msgs[-1]

    err_msg = rg.build_error_message("Ctx", "Erreur <ValueError> & crash")
    assert "&lt;ValueError&gt; &amp; crash" in err_msg


def test_pipeline_normalize_extracted_data_handles_fractions_and_strings():
    pipe = HyperionV10Pipeline()
    raw = {
        "course": {
            "nom": "PRIX TEST",
            "hippodrome": "DEAUVILLE",
            "date": "2026-12-04",
            "distance": "1900",
            "numero_reunion": "1",
            "numero_course": "4",
        },
        "partants": [
            {"numero": "1", "nom": "H1", "cote": "5/1", "gains_totaux": "112 515", "poids": "58,5", "age": "5"},
            {"numero": "2", "nom": "H2", "cote": "Evens", "gains_totaux": 50000, "poids": 57.0, "age": 4},
            {"numero": "3", "nom": "H3", "cote": "3/2", "gains_totaux": 80000, "poids": 56.5, "age": 6},
        ],
    }
    courses = pipe._normalize_extracted_data(raw, "2026-12-04")
    assert len(courses) == 1
    c = courses[0]
    assert c["distance"] == 1900
    assert c["numero_reunion"] == 1
    assert c["numero_course"] == 4
    assert c["chevaux"][0]["cote"] == 6.0
    assert c["chevaux"][0]["gains_totaux"] == 112515.0
    assert c["chevaux"][0]["poids"] == 58.5
    assert c["chevaux"][1]["cote"] == 2.0
    assert c["chevaux"][2]["cote"] == 2.5
