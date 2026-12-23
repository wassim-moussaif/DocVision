"""
Shared Pydantic v2 data contract for DocVision (MVP 1).

Contract rules:
1. Pixel BBox (x1, y1, x2, y2) relative to the rendered/preprocessed page image.
2. 1-based original page_number / page_numbers preserved after splitting mixed PDFs.
3. No invented values: extracted fields default to None with optional provenance.
4. Category-specific schemas: invoice, receipt, form, report, and unknown.
5. Non-blocking validation: rule/math checks are stored in `validations` as flags.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Generic, Literal, Optional, TypeVar, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------------------
# Enums / Literals
# ---------------------------------------------------------------------------

DocumentCategory = Literal["invoice", "receipt", "form", "report", "unknown"]
FileType = Literal["pdf", "jpg", "jpeg", "png"]
PipelineStatus = Literal["success", "partial", "failed"]
TextSourceTier = Literal["tier1_pymupdf", "tier2_paddleocr"]
ExtractionSource = Literal["regex", "layoutlmv3", "heuristic", "pymupdf", "manual"]
ValidationSeverity = Literal["info", "warning", "error"]
TableSourceMethod = Literal["pymupdf", "pp_structure", "table_transformer", "heuristic"]

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 1. Core Geometry & Provenance (Rules 1, 2, 3)
# ---------------------------------------------------------------------------

class BBox(BaseModel):
    """Axis-aligned bounding box in pixels relative to the rendered/preprocessed page image."""

    model_config = ConfigDict(extra="forbid")

    x1: float = Field(..., ge=0.0, description="Left x-coordinate in pixels")
    y1: float = Field(..., ge=0.0, description="Top y-coordinate in pixels")
    x2: float = Field(..., ge=0.0, description="Right x-coordinate in pixels")
    y2: float = Field(..., ge=0.0, description="Bottom y-coordinate in pixels")

    @model_validator(mode="after")
    def check_order(self) -> "BBox":
        if self.x2 < self.x1:
            raise ValueError(f"Invalid bbox: x2 ({self.x2}) < x1 ({self.x1})")
        if self.y2 < self.y1:
            raise ValueError(f"Invalid bbox: y2 ({self.y2}) < y1 ({self.y1})")
        return self


class ExtractedField(BaseModel, Generic[T]):
    """Generic wrapper for any extracted value with optional provenance (no invented values)."""

    model_config = ConfigDict(extra="forbid")

    value: Optional[T] = None
    page_number: Optional[int] = Field(default=None, ge=1, description="1-based original page number")
    bbox: Optional[BBox] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source: Optional[ExtractionSource] = None


# ---------------------------------------------------------------------------
# 2. Track A Models: Pages, Text Extraction & Classification
# ---------------------------------------------------------------------------

class TextBlock(BaseModel):
    """Unified text block produced once per page by Tier 1 (PyMuPDF) or Tier 2 (PaddleOCR)."""

    model_config = ConfigDict(extra="forbid")

    block_id: str
    page_number: int = Field(..., ge=1, description="1-based original page number")
    text: str
    bbox: BBox
    reading_order: int = Field(..., ge=0)
    source_tier: TextSourceTier
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    language: Optional[str] = Field(default=None, description="e.g. 'fr', 'en'")


class PageClassification(BaseModel):
    """Page-level classification result with unknown fallback."""

    model_config = ConfigDict(extra="forbid")

    category: DocumentCategory = "unknown"
    confidence: float = Field(..., ge=0.0, le=1.0)
    is_fallback: bool = False


class PageData(BaseModel):
    """Rendered/preprocessed page plus extracted text blocks and page classification."""

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(..., ge=1, description="1-based original page number")
    width: int = Field(..., gt=0, description="Image width in pixels")
    height: int = Field(..., gt=0, description="Image height in pixels")
    is_digital: bool
    image_path: str
    original_image_path: Optional[str] = None
    skew_angle_deg: float = 0.0
    text_blocks: list[TextBlock] = Field(default_factory=list)
    classification: Optional[PageClassification] = None
    ocr_failed: bool = False
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 3. Track B Models: Layout Regions, Tables & Figures
# ---------------------------------------------------------------------------

class LayoutRegion(BaseModel):
    """Layout region detected by DocLayout-YOLO on a page image."""

    model_config = ConfigDict(extra="forbid")

    region_id: str
    page_number: int = Field(..., ge=1)
    label: str = Field(..., description="e.g. title, text, table, figure, caption, logo, signature")
    bbox: BBox
    confidence: float = Field(..., ge=0.0, le=1.0)


class TableArtifact(BaseModel):
    """Structured table reconstructed from a table crop (or digital PDF)."""

    model_config = ConfigDict(extra="forbid")

    table_id: str
    page_number: int = Field(..., ge=1)
    bbox: BBox
    source_method: TableSourceMethod
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    json_path: Optional[str] = None
    csv_path: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class FigureArtifact(BaseModel):
    """Cropped figure/visual element (logo & signature stored as optional metadata)."""

    model_config = ConfigDict(extra="forbid")

    figure_id: str
    page_number: int = Field(..., ge=1)
    label: str = Field(..., description="e.g. figure, chart, diagram, logo, signature")
    bbox: BBox
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    crop_path: Optional[str] = None
    caption: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 4. Category-Specific Field Schemas (Rule 4)
# ---------------------------------------------------------------------------

class LineItem(BaseModel):
    """Line item for invoices and receipts."""

    model_config = ConfigDict(extra="forbid")

    description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    line_total: Optional[float] = None


class InvoiceFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_type: Literal["invoice"] = "invoice"
    invoice_number: ExtractedField[str] = Field(default_factory=ExtractedField)
    issue_date: ExtractedField[str] = Field(default_factory=ExtractedField)
    vendor_name: ExtractedField[str] = Field(default_factory=ExtractedField)
    currency: ExtractedField[str] = Field(default_factory=ExtractedField)
    subtotal: ExtractedField[float] = Field(default_factory=ExtractedField)
    tax_amount: ExtractedField[float] = Field(default_factory=ExtractedField)
    total_amount: ExtractedField[float] = Field(default_factory=ExtractedField)
    line_items: list[LineItem] = Field(default_factory=list)


class ReceiptFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_type: Literal["receipt"] = "receipt"
    merchant_name: ExtractedField[str] = Field(default_factory=ExtractedField)
    date: ExtractedField[str] = Field(default_factory=ExtractedField)
    currency: ExtractedField[str] = Field(default_factory=ExtractedField)
    tax_amount: ExtractedField[float] = Field(default_factory=ExtractedField)
    total_amount: ExtractedField[float] = Field(default_factory=ExtractedField)
    items: list[LineItem] = Field(default_factory=list)


class FormKeyValue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    value: Optional[str] = None
    page_number: Optional[int] = Field(default=None, ge=1)
    label_bbox: Optional[BBox] = None
    value_bbox: Optional[BBox] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source: Optional[ExtractionSource] = None


class FormFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_type: Literal["form"] = "form"
    form_title: ExtractedField[str] = Field(default_factory=ExtractedField)
    fields: list[FormKeyValue] = Field(default_factory=list)


class ReportFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_type: Literal["report"] = "report"
    title: ExtractedField[str] = Field(default_factory=ExtractedField)
    authors: ExtractedField[str] = Field(default_factory=ExtractedField)
    date: ExtractedField[str] = Field(default_factory=ExtractedField)
    section_headings: list[str] = Field(default_factory=list)


class UnknownFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_type: Literal["unknown"] = "unknown"
    raw_key_values: list[FormKeyValue] = Field(default_factory=list)


ExtractedFieldsPayload = Annotated[
    Union[InvoiceFields, ReceiptFields, FormFields, ReportFields, UnknownFields],
    Field(discriminator="doc_type"),
]


# ---------------------------------------------------------------------------
# 5. Non-Blocking Validation (Rule 5) & Top-Level Output
# ---------------------------------------------------------------------------

class ValidationCheck(BaseModel):
    """Records a math/rule check as a non-blocking flag instead of raising."""

    model_config = ConfigDict(extra="forbid")

    rule: str = Field(..., description="e.g. 'invoice_math_check'")
    passed: bool
    message: str
    severity: ValidationSeverity = "warning"


class LogicalDocument(BaseModel):
    """A single logical document produced after classification and optional splitting."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    category: DocumentCategory = "unknown"
    category_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    page_numbers: list[int] = Field(..., min_length=1, description="1-based original page numbers")
    boundary_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    boundary_reasons: list[str] = Field(default_factory=list)
    layout_regions: list[LayoutRegion] = Field(default_factory=list)
    tables: list[TableArtifact] = Field(default_factory=list)
    figures: list[FigureArtifact] = Field(default_factory=list)
    extracted_fields: Optional[ExtractedFieldsPayload] = None
    validations: list[ValidationCheck] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_page_numbers(self) -> "LogicalDocument":
        if any(p < 1 for p in self.page_numbers):
            raise ValueError("All page_numbers must be 1-based (>= 1).")
        if self.extracted_fields is not None and self.extracted_fields.doc_type != self.category:
            raise ValueError(
                f"extracted_fields.doc_type ({self.extracted_fields.doc_type}) "
                f"must match category ({self.category})."
            )
        return self


class ExtractionResult(BaseModel):
    """Root JSON contract saved to data/outputs/ and consumed by Streamlit UI."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    run_id: str
    source_filename: str
    source_path: str
    file_type: FileType
    total_pages: int = Field(..., ge=1)
    status: PipelineStatus = "success"
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    pages: list[PageData] = Field(default_factory=list)
    documents: list[LogicalDocument] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)