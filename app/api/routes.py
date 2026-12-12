"""API endpoints for the Gemini Gateway backend."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.analysis import (
    AnalyzeNutritionRequest,
    AnalyzeNutritionResponse,
    HealthResponse,
)
from app.services.gemini_service import NutritionAnalyzer

router = APIRouter()


def _get_analyzer(request: Request) -> NutritionAnalyzer:
    return request.app.state.analyzer


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(request: Request) -> HealthResponse:
    analyzer = _get_analyzer(request)
    return HealthResponse(
        status="ok",
        version="1.0.0",
        gemini_configured=analyzer.is_configured,
        gemini_model=analyzer.model_name,
    )


@router.post(
    "/api/v1/analyze-nutrition",
    response_model=AnalyzeNutritionResponse,
    tags=["nutrition"],
)
async def analyze_nutrition(
    payload: AnalyzeNutritionRequest,
    request: Request,
) -> AnalyzeNutritionResponse:
    analyzer = _get_analyzer(request)
    return await analyzer.analyze(payload)
