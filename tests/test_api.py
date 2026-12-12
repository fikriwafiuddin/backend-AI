from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.verdicts import score_to_verdict
from app.main import create_app
from app.schemas.analysis import (
    AnalyzeNutritionRequest,
    AnalyzeNutritionResponse,
    NutrientItem,
    NutritionFacts,
)


class StubAnalyzer:
    def __init__(self, *, score: int = 74, fail_not_label: bool = False) -> None:
        self._score = score
        self._fail_not_label = fail_not_label
        self.last_request: AnalyzeNutritionRequest | None = None

    @property
    def is_configured(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "gemini-2.5-flash"

    async def analyze(
        self, payload: AnalyzeNutritionRequest
    ) -> AnalyzeNutritionResponse:
        self.last_request = payload
        if self._fail_not_label:
            raise ApiError(
                status_code=422,
                code="nutrition_label_not_found",
                message="Bukan tabel informasi nilai gizi.",
            )
        verdict, label = score_to_verdict(self._score)
        return AnalyzeNutritionResponse(
            score=self._score,
            verdict=verdict,
            verdict_label=label,
            summary="Kandungan gula dan lemak cukup terkendali per sajian.",
            recommendation="Aman dikonsumsi sehari-hari dalam porsi wajar.",
            positive_highlights=["Protein 6 g per sajian"],
            cautions=["Gula 8 g per sajian"],
            nutrition=NutritionFacts(
                serving_size="200 ml",
                energy="120 kkal",
                nutrients=[
                    NutrientItem(name="Protein", amount="6 g", percent_akg="10%"),
                    NutrientItem(name="Gula", amount="8 g", percent_akg=None),
                ],
            ),
            model=self.model_name,
            elapsed_ms=123.4,
        )


def test_health_when_gemini_not_configured():
    app = create_app(
        settings=Settings(gemini_api_key="", gemini_model="gemini-2.5-flash")
    )
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["gemini_configured"] is False
    assert body["gemini_model"] == "gemini-2.5-flash"


def test_analyze_returns_503_when_api_key_missing():
    app = create_app(
        settings=Settings(gemini_api_key="", gemini_model="gemini-2.5-flash")
    )
    client = TestClient(app)
    res = client.post(
        "/api/v1/analyze-nutrition",
        json={"ocr_text": "INFORMASI NILAI GIZI\nEnergi Total 120 kkal"},
    )
    assert res.status_code == 503
    assert res.json()["error"]["code"] == "gemini_not_configured"


def test_analyze_success_with_stub_analyzer():
    stub = StubAnalyzer(score=78)
    app = create_app(
        settings=Settings(gemini_api_key="dummy", gemini_model="gemini-2.5-flash"),
        analyzer=stub,
    )
    client = TestClient(app)

    fake_jpeg_b64 = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")
    res = client.post(
        "/api/v1/analyze-nutrition",
        json={
            "ocr_text": "INFORMASI NILAI GIZI\nTakaran saji 200 ml\nProtein 6 g\nGula 8 g",
            "crop_image_base64": fake_jpeg_b64,
            "crop_mime_type": "image/jpeg",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["score"] == 78
    assert data["verdict"] == "baik_dikonsumsi"
    assert data["verdict_label"] == "Baik Dikonsumsi"
    assert len(data["nutrition"]["nutrients"]) == 2
    assert stub.last_request is not None
    assert "Protein 6 g" in stub.last_request.ocr_text


def test_analyze_rejects_blank_ocr_text():
    app = create_app(
        settings=Settings(gemini_api_key="dummy", gemini_model="gemini-2.5-flash"),
        analyzer=StubAnalyzer(),
    )
    client = TestClient(app)
    res = client.post("/api/v1/analyze-nutrition", json={"ocr_text": "   "})
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "validation_error"


def test_analyze_rejects_invalid_base64_in_real_service():
    app = create_app(
        settings=Settings(gemini_api_key="dummy-key", gemini_model="gemini-2.5-flash"),
    )
    client = TestClient(app)
    res = client.post(
        "/api/v1/analyze-nutrition",
        json={
            "ocr_text": "Energi 100 kkal",
            "crop_image_base64": "!!!not-base64!!!",
        },
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "invalid_image_base64"


def test_analyze_propagates_not_nutrition_label_error():
    app = create_app(
        settings=Settings(gemini_api_key="dummy", gemini_model="gemini-2.5-flash"),
        analyzer=StubAnalyzer(fail_not_label=True),
    )
    client = TestClient(app)
    res = client.post(
        "/api/v1/analyze-nutrition",
        json={"ocr_text": "Halo ini bukan label gizi"},
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "nutrition_label_not_found"
