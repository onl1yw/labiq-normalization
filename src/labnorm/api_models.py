from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class JobAccepted(BaseModel):
    job_id: str = Field(examples=["a4a7f312bb48"])
    input_type: Literal["image", "ocr_row"]
    status: str = "queued"
    status_url: str
    csv_url: str


class JobStatus(BaseModel):
    id: str
    filename: str
    input_type: Literal["image", "ocr_row"] = "image"
    status: str
    stage: str
    message: str
    progress: float
    created_at: float
    updated_at: float
    result: dict[str, Any] | None = None
    error: str | None = None


class OcrRowRequest(BaseModel):
    raw_row_text: str = Field(
        min_length=1,
        examples=["Гемоглобин | 161 | г/л | 132-172"],
        description="Complete OCR row as evidence, with cells in their printed order",
    )
    raw_name: str = Field(min_length=1, examples=["Гемоглобин"])
    raw_value_text: str = Field(min_length=1, examples=["161"])
    raw_value: float | None = Field(default=None, examples=[161])
    value_modifier: Literal["<", "<=", ">", ">=", "~"] | None = None
    panel_name: str | None = Field(default=None, examples=["Общий анализ крови"])
    raw_unit: str | None = Field(default=None, examples=["г/л"])
    normalized_unit: str | None = Field(default=None, examples=["g/L"])
    reference_low: float | None = Field(default=None, examples=[132])
    reference_high: float | None = Field(default=None, examples=[172])
    reference_text: str | None = Field(default=None, examples=["132-172"])
    abnormal_flag: str | None = None
    method: str | None = None
    comment: str | None = None
    sample_type: str | None = Field(default=None, examples=["Кровь (ЭДТА)"])
    document_sample_type: str | None = Field(default=None, examples=["Кровь (ЭДТА)"])
    document_equipment: list[str] = Field(
        default_factory=list,
        examples=[["Alifax test 1", "Mindray BC-6200"]],
    )
    document_method_context: list[str] = Field(default_factory=list)
