"""Extractor interface."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from invoice_agent.models import ExtractionResult


class ExtractionError(RuntimeError):
    """Raised when a document cannot be processed at all."""


@runtime_checkable
class InvoiceExtractor(Protocol):
    name: str

    def extract(self, document: bytes, content_type: str = "text/plain") -> ExtractionResult:
        """Turn a raw document into structured invoice fields with per-field confidence."""
        ...
