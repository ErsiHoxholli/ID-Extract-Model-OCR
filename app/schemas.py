from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


DocumentType = Literal["id_card", "passport"]
SideType = Literal["front", "back", "unknown"]


class FieldValue(BaseModel):
    value: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ProcessingMs(BaseModel):
    preprocess: int = 0
    ocr: int = 0
    extract: int = 0
    total: int = 0


class ExtractResponse(BaseModel):
    document_type: DocumentType
    side: SideType = "unknown"
    fields: Dict[str, FieldValue] = Field(default_factory=dict)
    overall_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    warnings: List[str] = Field(default_factory=list)
    processing_ms: ProcessingMs = Field(default_factory=ProcessingMs)
    debug: Optional[dict] = None

    @field_validator("warnings")
    @classmethod
    def dedupe_warnings(cls, values: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for value in values:
            if value not in seen:
                out.append(value)
                seen.add(value)
        return out
