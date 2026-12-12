"""Request, response, and Gemini structured output schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from app.core.verdicts import VerdictCode


class NutrientItem(BaseModel):
    name: str = Field(description="Nama zat gizi, misalnya Gula, Lemak Total, Natrium")
    amount: str = Field(description="Jumlah beserta satuan, misalnya '11 g' atau '55 mg'")
    percent_akg: str | None = Field(
        default=None,
        description="Persen AKG bila tercantum, misalnya '4%', atau null bila tidak ada",
    )


class NutritionFacts(BaseModel):
    product_name: str | None = Field(
        default=None,
        description="Nama/jenis produk jika terlihat di teks atau gambar, jika tidak null",
    )
    serving_size: str | None = Field(
        default=None, description="Takaran saji, misalnya '100 ml' atau '25 g'"
    )
    servings_per_package: str | None = Field(
        default=None, description="Jumlah sajian per kemasan, misalnya '1 sajian'"
    )
    energy: str | None = Field(
        default=None, description="Energi total per sajian, misalnya '70 kkal'"
    )
    energy_from_fat: str | None = Field(
        default=None, description="Energi dari lemak jika tercantum, misalnya '15 kkal'"
    )
    nutrients: list[NutrientItem] = Field(
        default_factory=list,
        description="Daftar zat gizi yang terbaca dari tabel informasi nilai gizi",
    )


class GeminiNutritionOutput(BaseModel):
    """Schema enforced on Gemini structured JSON output."""

    is_nutrition_label: bool = Field(
        description="True jika teks/gambar benar-benar berisi Informasi Nilai Gizi produk."
    )
    score: int = Field(
        ge=0,
        le=100,
        description="Skor kelayakan konsumsi 0-100 berdasarkan rubrik gizi.",
    )
    summary: str = Field(
        description="Ringkasan singkat 1-2 kalimat dalam Bahasa Indonesia mengenai profil gizi produk."
    )
    recommendation: str = Field(
        description="Saran konsumsi praktis 2-3 kalimat dalam Bahasa Indonesia (seberapa sering/porsi wajar)."
    )
    positive_highlights: list[str] = Field(
        default_factory=list,
        description="Poin positif kandungan gizi (maks 4 poin singkat).",
    )
    cautions: list[str] = Field(
        default_factory=list,
        description="Poin yang perlu diperhatikan/dibatasi (maks 4 poin singkat).",
    )
    nutrition: NutritionFacts = Field(
        default_factory=NutritionFacts,
        description="Rincian terstruktur nilai gizi yang terbaca.",
    )


class AnalyzeNutritionRequest(BaseModel):
    ocr_text: str = Field(
        min_length=1,
        max_length=12000,
        description="Teks hasil OCR on-device dari area tabel informasi nilai gizi.",
    )
    crop_image_base64: str | None = Field(
        default=None,
        description="Opsional: gambar crop JPEG (base64) dari YOLO untuk membantu koreksi typo OCR.",
    )
    crop_mime_type: str = Field(default="image/jpeg")

    @field_validator("ocr_text")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ocr_text tidak boleh kosong.")
        return cleaned

    @field_validator("crop_mime_type")
    @classmethod
    def validate_mime_type(cls, value: str) -> str:
        allowed = {"image/jpeg", "image/png", "image/webp"}
        cleaned = value.strip().lower()
        if cleaned not in allowed:
            raise ValueError(f"crop_mime_type harus salah satu dari {sorted(allowed)}")
        return cleaned


class AnalyzeNutritionResponse(BaseModel):
    score: int = Field(ge=0, le=100)
    verdict: VerdictCode
    verdict_label: str
    summary: str
    recommendation: str
    positive_highlights: list[str]
    cautions: list[str]
    nutrition: NutritionFacts
    model: str
    elapsed_ms: float


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    gemini_configured: bool
    gemini_model: str
