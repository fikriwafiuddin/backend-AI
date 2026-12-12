from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from app.core.config import load_settings
from app.main import create_app


@pytest.mark.skipif(
    not (os.getenv("GEMINI_API_KEY") or load_settings().gemini_configured),
    reason="GEMINI_API_KEY not set; skipping live Gemini test.",
)
def test_live_gemini_nutrition_analysis():
    app = create_app()
    client = TestClient(app)
    sample_ocr = (
        "INFORMASI NILAI GIZI\n"
        "Takaran Saji 200 ml | 1 Sajian per kemasan\n"
        "Energi Total 120 kkal | Energi dari Lemak 45 kkal\n"
        "Lemak Total 5 g | 7%\n"
        "Lemak Jenuh 3 g | 15%\n"
        "Protein 6 g | 10%\n"
        "Karbohidrat Total 13 g | 4%\n"
        "Gula 10 g\n"
        "Natrium 90 mg | 6%"
    )
    res = client.post("/api/v1/analyze-nutrition", json={"ocr_text": sample_ocr})
    assert res.status_code == 200
    body = res.json()
    assert 0 <= body["score"] <= 100
    assert body["verdict"] in {
        "baik_dikonsumsi",
        "batasi_konsumsi",
        "kurang_disarankan",
    }
    assert body["summary"]
    assert body["recommendation"]
