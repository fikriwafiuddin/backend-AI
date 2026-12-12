"""Gemini 2.5 Flash service for structured nutrition analysis."""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import time
from typing import Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.verdicts import clamp_score, score_to_verdict
from app.schemas.analysis import (
    AnalyzeNutritionRequest,
    AnalyzeNutritionResponse,
    GeminiNutritionOutput,
)

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """Kamu adalah ahli gizi klinis Indonesia yang menilai kelayakan konsumsi produk makanan/minuman kemasan berdasarkan label Informasi Nilai Gizi.

Aturan ketat:
1. Semua teks jawaban WAJIB dalam Bahasa Indonesia yang jelas, objektif, dan mudah dipahami masyarakat umum.
2. JANGAN PERNAH mengarang angka atau zat gizi yang tidak tercantum di teks OCR maupun gambar potongan tabel gizi. Gunakan gambar (jika disertakan) HANYA untuk memperbaiki kesalahan baca/typo OCR (misalnya '119' yang sebenarnya '11 g', atau 'mq' yang sebenarnya 'mg').
3. Jika teks dan gambar sama sekali BUKAN Informasi Nilai Gizi atau tidak memuat informasi gizi yang bisa dinilai, set `is_nutrition_label` = false.
4. Gunakan rubrik skor kelayakan konsumsi (0-100) berikut secara konsisten untuk 1 sajian:
   - Mulai dari skor dasar 70.
   - Pengurangan:
     * Gula tinggi (>= 10g: -15; >= 20g: -28; >= 30g: -38)
     * Natrium/Garam tinggi (>= 300mg: -10; >= 600mg: -22; >= 1000mg: -32)
     * Lemak jenuh tinggi (>= 4g: -10; >= 8g: -20)
     * Lemak trans > 0g (-15)
     * Energi sangat tinggi per sajian (>= 350 kkal dengan rendah serat/protein: -10)
   - Penambahan:
     * Protein baik (>= 5g: +8; >= 10g: +15)
     * Serat pangan baik (>= 3g: +10; >= 6g: +16)
     * Rendah gula (<= 3g: +8) dan rendah natrium (<= 140mg: +6)
     * Mengandung mikronutrien/vitamin/mineral berarti (>= 15% AKG): +5
   - Batasi skor akhir antara 0 sampai 100.
5. `positive_highlights` dan `cautions` masing-masing maksimal 4 poin singkat dan spesifik menyebutkan angkanya jika ada.
6. `recommendation` berisi saran konsumsi yang konkret (misalnya cocok untuk harian, sebaiknya dibatasi porsinya, atau perhatikan asupan gula/garam harian).
"""


class NutritionAnalyzer(Protocol):
    @property
    def is_configured(self) -> bool: ...

    @property
    def model_name(self) -> str: ...

    async def analyze(
        self, payload: AnalyzeNutritionRequest
    ) -> AnalyzeNutritionResponse: ...


class GeminiNutritionService:
    def __init__(self, settings: Settings, timeout_seconds: float = 45.0) -> None:
        self._settings = settings
        self._timeout_seconds = timeout_seconds
        self._client: genai.Client | None = (
            genai.Client(api_key=settings.gemini_api_key)
            if settings.gemini_configured
            else None
        )

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    @property
    def model_name(self) -> str:
        return self._settings.gemini_model

    def _decode_optional_image(self, payload: AnalyzeNutritionRequest) -> bytes | None:
        if not payload.crop_image_base64:
            return None
        try:
            raw = base64.b64decode(payload.crop_image_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ApiError(
                status_code=422,
                code="invalid_image_base64",
                message="Format gambar crop base64 tidak valid.",
            ) from exc

        if len(raw) > self._settings.max_crop_image_bytes:
            raise ApiError(
                status_code=413,
                code="image_too_large",
                message="Ukuran gambar crop melebihi batas 2 MB.",
            )
        return raw

    async def analyze(
        self, payload: AnalyzeNutritionRequest
    ) -> AnalyzeNutritionResponse:
        if self._client is None:
            raise ApiError(
                status_code=503,
                code="gemini_not_configured",
                message=(
                    "GEMINI_API_KEY belum dikonfigurasi di server backend. "
                    "Tambahkan GEMINI_API_KEY di file backend/.env lalu restart server."
                ),
            )

        crop_bytes = self._decode_optional_image(payload)
        user_prompt = (
            "Berikut teks hasil OCR dari tabel Informasi Nilai Gizi yang dipotong oleh YOLO:\n\n"
            f"```\n{payload.ocr_text}\n```\n\n"
            "Analisa nilai gizi produk tersebut dan berikan hasil terstruktur sesuai schema."
        )

        contents: list[types.Part] = [types.Part.from_text(text=user_prompt)]
        if crop_bytes is not None:
            contents.append(
                types.Part.from_bytes(
                    data=crop_bytes,
                    mime_type=payload.crop_mime_type,
                )
            )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=GeminiNutritionOutput,
        )

        started = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                self._client.aio.models.generate_content(
                    model=self._settings.gemini_model,
                    contents=contents,
                    config=config,
                ),
                timeout=self._timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            logger.warning("Gemini request timed out after %.1fs", self._timeout_seconds)
            raise ApiError(
                status_code=504,
                code="gemini_timeout",
                message="Permintaan ke Gemini melewati batas waktu. Silakan coba lagi.",
            ) from exc
        except genai_errors.APIError as exc:
            err_code = getattr(exc, "code", None)
            err_status = getattr(exc, "status", None)
            err_msg = getattr(exc, "message", None)
            logger.warning(
                "Gemini APIError (model=%s, code=%s, status=%s): %s",
                self._settings.gemini_model,
                err_code,
                err_status,
                err_msg,
            )
            detail_msg = (
                f"Gagal memperoleh respons dari layanan Gemini ({err_code or 'APIError'}: {err_status or err_msg})."
                if (err_code or err_status or err_msg)
                else "Gagal memperoleh respons dari layanan Gemini."
            )
            raise ApiError(
                status_code=502,
                code="gemini_error",
                message=detail_msg,
                details={"status": err_code, "reason": err_status},
            ) from exc

        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)

        parsed = response.parsed
        if not isinstance(parsed, GeminiNutritionOutput):
            if response.text:
                try:
                    parsed = GeminiNutritionOutput.model_validate_json(response.text)
                except Exception as exc:
                    raise ApiError(
                        status_code=502,
                        code="gemini_invalid_response",
                        message="Respons Gemini tidak sesuai format terstruktur.",
                    ) from exc
            else:
                raise ApiError(
                    status_code=502,
                    code="gemini_invalid_response",
                    message="Gemini tidak mengembalikan hasil analisa.",
                )

        if not parsed.is_nutrition_label:
            raise ApiError(
                status_code=422,
                code="nutrition_label_not_found",
                message=(
                    "Teks yang terbaca tidak dikenali sebagai Informasi Nilai Gizi. "
                    "Pastikan foto fokus pada tabel Informasi Nilai Gizi lalu coba lagi."
                ),
            )

        score = clamp_score(parsed.score)
        verdict, verdict_label = score_to_verdict(score)

        return AnalyzeNutritionResponse(
            score=score,
            verdict=verdict,
            verdict_label=verdict_label,
            summary=parsed.summary.strip(),
            recommendation=parsed.recommendation.strip(),
            positive_highlights=[p.strip() for p in parsed.positive_highlights if p.strip()],
            cautions=[c.strip() for c in parsed.cautions if c.strip()],
            nutrition=parsed.nutrition,
            model=self._settings.gemini_model,
            elapsed_ms=elapsed_ms,
        )
