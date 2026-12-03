"""Offline, deterministic extractor.

Stands in for Azure AI Document Intelligence when no keys are configured. It accepts:

* JSON documents shaped like :class:`~invoice_agent.models.Invoice` (pre-extracted payloads), and
* plain-text invoices (i.e. the text layer / OCR output of a PDF) in any of several vendor
  layouts. Label synonyms, common date formats, currency symbols, thousands separators and
  typical OCR character confusions (``O``/``0``, ``l``/``1``, ``S``/``5``) are handled.

It is a heuristic parser, not a machine-learning model; field-accuracy numbers produced with it
measure this parser on synthetic documents, not Azure Document Intelligence.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

from pydantic import ValidationError

from invoice_agent.extraction.base import ExtractionError
from invoice_agent.models import ExtractionResult, Invoice, InvoiceLine

CLEAN = 0.95
CORRECTED = 0.80

_LABELS: dict[str, list[str]] = {
    "invoice_number": [r"invoice\s*(?:no\.?|number|#)", r"bill\s*number", r"invoice\s*id"],
    "vendor_id": [r"vendor\s*id", r"supplier\s*(?:id|code)", r"vendor\s*code"],
    "vendor_name": [r"vendor(?:\s*name)?", r"supplier(?:\s*name)?", r"from"],
    "po_number": [
        r"p\.?o\.?\s*(?:number|no\.?|#)",
        r"customer\s*po",
        r"purchase\s*order(?:\s*ref(?:erence)?)?",
    ],
    "invoice_date": [r"invoice\s*date", r"date\s*of\s*issue", r"date"],
    "currency": [r"currency"],
    "subtotal": [r"sub\s*-?total", r"net\s*amount"],
    "tax": [r"tax(?:\s*\(\s*[\d.]+\s*%\s*\))?", r"vat", r"sales\s*tax"],
    "total": [
        r"total\s*due",
        r"amount\s*due(?:\s*\(\s*[A-Z]{3}\s*\))?",
        r"invoice\s*total",
        r"total",
    ],
}

_OCR_DIGIT_MAP = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5"})
_CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP"}
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d-%b-%Y")

_PIPE_ROW = re.compile(
    r"^\s*([A-Z0-9][A-Z0-9\-]+)\s*\|\s*(.*?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*$"
)
_AT_ROW = re.compile(
    r"^\s*([A-Z0-9][A-Z0-9\-]+)\s{2,}(.+?)\s+x\s*(\S+)\s*@\s*(\S+)\s*=\s*(\S+)\s*$"
)


class _Tracker:
    """Records per-field confidence as values are parsed."""

    def __init__(self) -> None:
        self.conf: dict[str, float] = {}
        self.warnings: list[str] = []

    def set(self, field: str, corrected: bool) -> None:
        self.conf[field] = CORRECTED if corrected else CLEAN
        if corrected:
            self.warnings.append(f"OCR correction applied to {field}")


def parse_amount(raw: str) -> tuple[Decimal | None, bool]:
    """Parse ``"$1,234.50"`` / ``"1,2S4.5O"``-style amounts. Returns (value, corrected)."""
    s = raw.strip()
    for sym in _CURRENCY_SYMBOLS:
        s = s.replace(sym, "")
    s = re.sub(r"\b[A-Z]{3}\b", "", s).strip().replace(",", "").replace(" ", "")
    if not s:
        return None, False
    fixed = s.translate(_OCR_DIGIT_MAP)
    corrected = fixed != s
    try:
        value = Decimal(fixed)
    except InvalidOperation:
        return None, False
    if not value.is_finite():  # "NaN"/"Infinity" would poison every later comparison
        return None, False
    return value, corrected


def parse_date(raw: str) -> date | None:
    s = raw.strip().rstrip(".")
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    fixed = s.translate(_OCR_DIGIT_MAP) if re.search(r"\d", s) else s
    if fixed != s:
        return parse_date(fixed)
    return None


def _normalize_identifier(raw: str) -> tuple[str, bool]:
    """Fix OCR letter/digit confusion inside the numeric part of identifiers like PO-45O123.

    Only applied when the corrected remainder is purely numeric, so legitimately alphanumeric
    codes (``SKU-A``, ``BOLT-XL``) are left untouched.
    """
    value = raw.strip()
    m = re.match(r"^([A-Za-z]+-?)(.*)$", value)
    prefix, rest = m.groups() if m else ("", value)
    fixed_rest = rest.translate(_OCR_DIGIT_MAP)
    if not fixed_rest.isdigit():
        return value, False
    return prefix.upper() + fixed_rest, fixed_rest != rest


def _find_label_values(text: str) -> dict[str, str]:
    """Map field -> raw value for 'Label: value' lines (first label synonym wins)."""
    found: dict[str, str] = {}
    lines = text.splitlines()
    for field, patterns in _LABELS.items():
        for pat in patterns:
            rx = re.compile(rf"^\s*{pat}\s*[:#]\s*(.+?)\s*$", re.IGNORECASE)
            for line in lines:
                m = rx.match(line)
                if m:
                    found[field] = m.group(1)
                    break
            if field in found:
                break
    # "Amount Due (USD): 123.45" carries the currency in the label
    m = re.search(r"amount\s*due\s*\(\s*([A-Z]{3})\s*\)", text, re.IGNORECASE)
    if m and "currency" not in found:
        found["currency"] = m.group(1).upper()
    return found


def _parse_lines(text: str, tracker: _Tracker) -> list[InvoiceLine]:
    out: list[InvoiceLine] = []
    any_corrected = False
    for line in text.splitlines():
        m = _PIPE_ROW.match(line) or _AT_ROW.match(line)
        if not m:
            continue
        sku, desc, qty_raw, price_raw, amt_raw = m.groups()
        if sku.upper() == "SKU":
            continue
        qty, c1 = parse_amount(qty_raw)
        price, c2 = parse_amount(price_raw)
        amount, c3 = parse_amount(amt_raw)
        sku_fixed, c4 = _normalize_identifier(sku)
        any_corrected |= c1 or c2 or c3 or c4
        out.append(
            InvoiceLine(
                sku=sku_fixed,
                description=desc.strip() or None,
                quantity=qty,
                unit_price=price,
                amount=amount,
            )
        )
    if out:
        tracker.set("line_items", any_corrected)
    return out


class OfflineExtractor:
    """Deterministic rule-based extractor (no network, no keys)."""

    name = "offline-heuristic"

    def extract(self, document: bytes, content_type: str = "text/plain") -> ExtractionResult:
        try:
            text = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ExtractionError(
                "Offline extractor only supports UTF-8 text or JSON documents; "
                "configure Azure Document Intelligence for PDFs/images."
            ) from exc
        if content_type == "application/json" or text.lstrip().startswith("{"):
            return self._from_json(text)
        return self._from_text(text)

    def _from_json(self, text: str) -> ExtractionResult:
        try:
            invoice = Invoice.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError, RecursionError) as exc:
            raise ExtractionError(f"Invalid invoice JSON: {exc}") from exc
        conf = {
            f: 1.0
            for f, v in invoice.model_dump().items()
            if v not in (None, [], "") and f != "lines"
        }
        if invoice.lines:
            conf["line_items"] = 1.0
        return ExtractionResult(invoice=invoice, field_confidence=conf, extractor=self.name)

    def _from_text(self, text: str) -> ExtractionResult:
        t = _Tracker()
        raw = _find_label_values(text)
        inv = Invoice()

        if "invoice_number" in raw:
            inv.invoice_number = raw["invoice_number"].strip()
            t.set("invoice_number", False)
        if "vendor_id" in raw:
            inv.vendor_id, c = _normalize_identifier(raw["vendor_id"])
            t.set("vendor_id", c)
        if "vendor_name" in raw:
            inv.vendor_name = raw["vendor_name"].strip()
            t.set("vendor_name", False)
        if "po_number" in raw:
            inv.po_number, c = _normalize_identifier(raw["po_number"])
            t.set("po_number", c)
        if "invoice_date" in raw:
            d = parse_date(raw["invoice_date"])
            if d:
                inv.invoice_date = d
                t.set("invoice_date", False)
        for money_field in ("subtotal", "tax", "total"):
            if money_field in raw:
                val, c = parse_amount(raw[money_field])
                if val is not None:
                    setattr(inv, money_field, val)
                    t.set(money_field, c)
        if "currency" in raw:
            inv.currency = raw["currency"].strip().upper()[:3]
            t.set("currency", False)
        elif "total" in raw:
            code_match = re.search(r"\b([A-Z]{3})\b", raw["total"])
            if code_match:
                inv.currency = code_match.group(1)
                t.set("currency", False)
            else:
                for sym, code in _CURRENCY_SYMBOLS.items():
                    if sym in raw["total"]:
                        inv.currency = code
                        t.set("currency", False)
                        break

        inv.lines = _parse_lines(text, t)
        return ExtractionResult(
            invoice=inv, field_confidence=t.conf, extractor=self.name, warnings=t.warnings
        )
