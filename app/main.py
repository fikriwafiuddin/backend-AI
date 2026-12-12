"""FastAPI application entrypoint for NutriScan Gemini Gateway."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import Settings, load_settings
from app.core.errors import register_exception_handlers
from app.services.gemini_service import GeminiNutritionService, NutritionAnalyzer


def create_app(
    settings: Settings | None = None,
    analyzer: NutritionAnalyzer | None = None,
) -> FastAPI:
    resolved_settings = settings or load_settings()

    app = FastAPI(
        title="NutriScan Gemini Gateway",
        description=(
            "Lightweight FastAPI gateway yang meneruskan hasil OCR tabel Informasi Nilai Gizi "
            "dari aplikasi mobile Flutter (YOLO + ML Kit OCR) ke Gemini LLM."
        ),
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = resolved_settings
    app.state.analyzer = analyzer or GeminiNutritionService(resolved_settings)

    register_exception_handlers(app)
    app.include_router(router)
    return app


app = create_app()
