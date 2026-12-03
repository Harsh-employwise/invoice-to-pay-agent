"""Seeded, reproducible synthetic AP dataset: vendors, POs, goods receipts and labeled invoices.

Each invoice is rendered as text (standing in for the text layer/OCR output of a PDF) in one of
three vendor layouts, with ground-truth fields and the expected routing outcome. Realistic
exceptions are injected at configurable rates, plus OCR noise that is either recoverable
(character confusions) or unrecoverable (dropped lines, transposed digits).

Usage::

    python -m invoice_agent.synthetic.generator --n 400 --seed 7 --out data/synthetic
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from invoice_agent.erp.memory import InMemoryERP
from invoice_agent.models import (
    ExceptionCode,
    GoodsReceipt,
    GRLine,
    Invoice,
    InvoiceLine,
    POLine,
    PurchaseOrder,
    Vendor,
)

CENT = Decimal("0.01")
HIGH_VALUE_THRESHOLD = Decimal("25000")

# scenario -> (weight, expected exception codes). Empty codes == expected touchless.
SCENARIOS: dict[str, tuple[float, list[ExceptionCode]]] = {
    "clean": (0.54, []),
    "within_tolerance": (0.06, []),
    "price_variance": (0.08, [ExceptionCode.PRICE_VARIANCE]),
    "short_shipment": (0.07, [ExceptionCode.QTY_EXCEEDS_RECEIVED]),
    "missing_po": (0.04, [ExceptionCode.MISSING_PO]),
    "duplicate": (0.05, [ExceptionCode.DUPLICATE_INVOICE]),
    "currency_mismatch": (0.03, [ExceptionCode.CURRENCY_MISMATCH]),
    "inactive_vendor": (0.02, [ExceptionCode.VENDOR_INACTIVE]),
    "high_value": (0.06, [ExceptionCode.HIGH_VALUE]),
    "missing_grn": (0.03, [ExceptionCode.MISSING_GOODS_RECEIPT]),
    "unknown_line": (0.02, [ExceptionCode.LINE_NOT_ON_PO]),
}

OCR_NOISE_RATE = 0.12
OCR_UNRECOVERABLE_SHARE = 0.30
LAYOUT_WEIGHTS = {"A": 0.5, "B": 0.3, "C": 0.2}

_COMPANY_WORDS = [
    "Acme",
    "Summit",
    "Harbor",
    "Pioneer",
    "Granite",
    "Cascade",
    "Beacon",
    "Northgate",
    "Ironwood",
    "Bluewater",
    "Redline",
    "Keystone",
    "Silverline",
    "Evergreen",
    "Atlas",
    "Meridian",
    "Frontier",
    "Crescent",
    "Lakeside",
    "Prairie",
    "Vertex",
    "Orion",
    "Sterling",
    "Copperfield",
    "Brightway",
    "Westbrook",
    "Highland",
    "Riverside",
    "Oakridge",
    "Falcon",
]
_COMPANY_SUFFIX = [
    "Industrial Supply",
    "Packaging Co.",
    "Logistics LLC",
    "Components Inc.",
    "Electrical Ltd",
    "Fasteners Corp",
    "Chemicals Inc.",
    "Tools & Hardware",
]
_PRODUCTS = [
    "Hex bolts M8",
    "Stretch wrap 18in",
    "Corrugated box 12x12",
    "Pallet jack wheel",
    "LED panel 2x4",
    "Nitrile gloves L",
    "Safety glasses",
    "Cable ties 300mm",
    "Hydraulic hose 1/2in",
    "Shrink film roll",
    "Label stock 4x6",
    "Packing tape 48mm",
    "Steel shelving bracket",
    "Forklift battery cell",
    "Industrial degreaser 5L",
    "Copper wire 12AWG",
    "Bearing 6204",
    "Air filter 20x25",
    "Floor marking tape",
    "Hand truck",
    "Conveyor roller",
    "Zip bags 6x9",
    "Wood pallet 48x40",
    "Dock bumper",
]


class LabeledInvoice(BaseModel):
    id: str
    document: str
    content_type: str = "text/plain"
    layout: str
    scenario: str
    ocr_noise: str = "none"  # none | recoverable | unrecoverable
    expected_needs_review: bool
    expected_codes: list[ExceptionCode] = Field(default_factory=list)
    truth: Invoice
    duplicate_of: str | None = None


class Dataset(BaseModel):
    seed: int
    vendors: list[Vendor]
    purchase_orders: list[PurchaseOrder]
    goods_receipts: list[GoodsReceipt]
    invoices: list[LabeledInvoice]


@dataclass
class _VendorProfile:
    vendor: Vendor
    tax_rate: Decimal
    inv_prefix: str
    next_no: int
    catalog: list[tuple[str, str, Decimal]] = field(default_factory=list)


def _money(x: Decimal | float) -> Decimal:
    return Decimal(str(x)).quantize(CENT, rounding=ROUND_HALF_UP)


def _fmt(x: Decimal, thousands: bool = False) -> str:
    return f"{x:,.2f}" if thousands else f"{x:.2f}"


def _fmt_qty(q: Decimal) -> str:
    return str(int(q)) if q == q.to_integral_value() else str(q)


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------
def render(inv: Invoice, layout: str) -> str:
    assert inv.total is not None and inv.subtotal is not None and inv.tax is not None
    cur = inv.currency or "USD"
    if layout == "A":
        out = [
            "INVOICE",
            f"Vendor: {inv.vendor_name}",
            f"Vendor ID: {inv.vendor_id}",
            f"Invoice No: {inv.invoice_number}",
            f"Invoice Date: {inv.invoice_date.isoformat() if inv.invoice_date else ''}",
        ]
        if inv.po_number:
            out.append(f"PO Number: {inv.po_number}")
        out += [f"Currency: {cur}", "", "SKU | Description | Qty | Unit Price | Amount"]
        for ln in inv.lines:
            out.append(
                f"{ln.sku} | {ln.description} | {_fmt_qty(ln.quantity)} | "
                f"{ln.unit_price} | {_fmt(ln.amount)}"
            )
        out += [
            "",
            f"Subtotal: {_fmt(inv.subtotal)}",
            f"Tax: {_fmt(inv.tax)}",
            f"Total Due: {_fmt(inv.total)}",
        ]
        return "\n".join(out) + "\n"
    if layout == "B":
        d = inv.invoice_date.strftime("%d/%m/%Y") if inv.invoice_date else ""
        out = [
            "TAX INVOICE",
            f"From: {inv.vendor_name}",
            f"Supplier ID: {inv.vendor_id}",
            "Bill To: Northwind Distribution Inc.",
            f"Invoice #: {inv.invoice_number}",
            f"Date: {d}",
        ]
        if inv.po_number:
            out.append(f"Customer PO: {inv.po_number}")
        out.append("")
        for ln in inv.lines:
            out.append(
                f"{ln.sku}  {ln.description}  x{_fmt_qty(ln.quantity)} @ {ln.unit_price} = "
                f"{_fmt(ln.amount, True)}"
            )
        out += [
            "",
            f"Net Amount: {_fmt(inv.subtotal, True)}",
            f"Sales Tax: {_fmt(inv.tax, True)}",
            f"Amount Due ({cur}): {_fmt(inv.total, True)}",
        ]
        return "\n".join(out) + "\n"
    # Layout C: no vendor ID printed, long-form date, ISO code on amounts
    d = inv.invoice_date.strftime("%B %d, %Y") if inv.invoice_date else ""
    out = [
        f"{(inv.vendor_name or '').upper()}",
        f"Supplier: {inv.vendor_name}",
        f"Bill Number: {inv.invoice_number}",
        f"Date of Issue: {d}",
    ]
    if inv.po_number:
        out.append(f"Purchase Order Ref: {inv.po_number}")
    out += ["", "SKU | Item | Qty | Price | Line Total"]
    for ln in inv.lines:
        out.append(
            f"{ln.sku} | {ln.description} | {_fmt_qty(ln.quantity)} | {cur} {ln.unit_price} | "
            f"{cur} {_fmt(ln.amount, True)}"
        )
    out += [
        "",
        f"Sub-total: {cur} {_fmt(inv.subtotal, True)}",
        f"Tax: {cur} {_fmt(inv.tax, True)}",
        f"Invoice Total: {cur} {_fmt(inv.total, True)}",
    ]
    return "\n".join(out) + "\n"


_CONFUSIONS = {"0": "O", "1": "l", "5": "S"}


def _swap_digit(value: str, rng: random.Random) -> str:
    idx = [i for i, ch in enumerate(value) if ch in _CONFUSIONS]
    if not idx:
        return value
    i = rng.choice(idx)
    return value[:i] + _CONFUSIONS[value[i]] + value[i + 1 :]


def add_recoverable_noise(text: str, rng: random.Random) -> str:
    """Letter/digit confusions in amounts, PO numbers and item rows (fixable by the parser)."""
    lines = text.splitlines()
    candidates = []
    for i, line in enumerate(lines):
        low = line.lower()
        if "|" in line and not line.startswith("SKU-"):
            continue
        if any(k in low for k in ("total", "subtotal", "sub-total", "net amount", "amount due")):
            candidates.append((i, "amount"))
        elif low.startswith(("po number", "customer po", "purchase order")):
            candidates.append((i, "po"))
        elif line.startswith("SKU-"):
            candidates.append((i, "row"))
    for i, kind in rng.sample(candidates, k=min(len(candidates), rng.randint(1, 3))):
        line = lines[i]
        if kind in ("amount", "po"):
            label, _, value = line.partition(":")
            head, _, num = value.rpartition("-") if kind == "po" else ("", "", value)
            num = _swap_digit(num, rng)
            value = f"{head}-{num}" if kind == "po" else num
            lines[i] = f"{label}:{value}"
        else:
            # corrupt the numeric tail of the row (qty/price/amount), not the description
            cut = max(line.rfind("|"), line.rfind("@"), line.rfind("="))
            lines[i] = line[:cut] + _swap_digit(line[cut:], rng)
    return "\n".join(lines) + "\n"


def add_unrecoverable_noise(text: str, rng: random.Random) -> tuple[str, str]:
    lines = text.splitlines()
    kind = rng.choice(["drop_po", "transpose_total", "drop_row"])
    if kind == "drop_po":
        kept = [
            ln
            for ln in lines
            if not ln.lower().startswith(("po number", "customer po", "purchase order"))
        ]
        if len(kept) != len(lines):
            return "\n".join(kept) + "\n", kind
        kind = "transpose_total"
    if kind == "transpose_total":
        for i, ln in enumerate(lines):
            low = ln.lower()
            if low.startswith(("total due", "amount due", "invoice total")):
                label, _, value = ln.partition(":")
                digits = [j for j, ch in enumerate(value) if ch.isdigit()]
                for a, b in itertools.pairwise(digits):
                    if value[a] != value[b] and b == a + 1:
                        value = value[:a] + value[b] + value[a] + value[b + 1 :]
                        break
                lines[i] = f"{label}:{value}"
                return "\n".join(lines) + "\n", kind
    rows = [i for i, ln in enumerate(lines) if ln.startswith("SKU-")]
    if len(rows) > 1:
        del lines[rng.choice(rows)]
    return "\n".join(lines) + "\n", "drop_row"


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
def _make_vendors(rng: random.Random, n: int = 30) -> list[_VendorProfile]:
    names = rng.sample(_COMPANY_WORDS, n)
    profiles = []
    for i, word in enumerate(names):
        r = rng.random()
        currency = "USD" if r < 0.8 else ("EUR" if r < 0.9 else "CAD")
        vendor = Vendor(
            vendor_id=f"V{1001 + i}",
            name=f"{word} {rng.choice(_COMPANY_SUFFIX)}",
            currency=currency,
            active=i < n - 2,  # last two vendors are blocked
        )
        catalog = []
        for j, prod in enumerate(rng.sample(_PRODUCTS, 8)):
            catalog.append(
                (f"SKU-{(i + 1) * 100 + j:04d}", prod, _money(Decimal(str(rng.uniform(2, 150)))))
            )
        profiles.append(
            _VendorProfile(
                vendor=vendor,
                tax_rate=Decimal(rng.choice(["0", "0.05", "0.0625", "0.08"])),
                inv_prefix=rng.choice(["INV-", "", "BILL-", "INV"]),
                next_no=rng.randint(10000, 90000),
                catalog=catalog,
            )
        )
    return profiles


def _choose(rng: random.Random, weights: dict[str, Any]) -> str:
    keys = list(weights)
    w = [weights[k][0] if isinstance(weights[k], tuple) else weights[k] for k in keys]
    return rng.choices(keys, weights=w, k=1)[0]


def _finalize(inv: Invoice, tax_rate: Decimal) -> None:
    for ln in inv.lines:
        ln.amount = _money(ln.quantity * ln.unit_price)
    inv.subtotal = _money(sum((ln.amount for ln in inv.lines), Decimal("0")))
    inv.tax = _money(inv.subtotal * tax_rate)
    inv.total = _money(inv.subtotal + inv.tax)


def generate_dataset(n: int = 400, seed: int = 7) -> Dataset:
    rng = random.Random(seed)
    profiles = _make_vendors(rng)
    active = [p for p in profiles if p.vendor.active]
    inactive = [p for p in profiles if not p.vendor.active]
    pos: list[PurchaseOrder] = []
    grns: list[GoodsReceipt] = []
    invoices: list[LabeledInvoice] = []
    po_seq, grn_seq = 450000, 780000
    start = date(2026, 1, 5)

    for k in range(n):
        inv_id = f"SYN-{k + 1:04d}"
        scenario = _choose(rng, SCENARIOS)
        if scenario == "duplicate" and not invoices:
            scenario = "clean"
        layout = _choose(rng, LAYOUT_WEIGHTS)
        inv_date = start + timedelta(days=rng.randint(0, 170))

        if scenario == "duplicate":
            original = rng.choice(invoices[max(0, len(invoices) - 60) :])
            truth = original.truth.model_copy(deep=True)
            num = truth.invoice_number or ""
            digits = "".join(ch for ch in num if ch.isdigit())
            # vendors re-send the same bill, often with the number formatted differently
            truth.invoice_number = rng.choice([num, digits, f"INV-{digits}", f"INV {digits}"])
            doc = render(truth, layout)
            codes = list(dict.fromkeys([ExceptionCode.DUPLICATE_INVOICE, *original.expected_codes]))
            invoices.append(
                LabeledInvoice(
                    id=inv_id,
                    document=doc,
                    layout=layout,
                    scenario=scenario,
                    expected_needs_review=True,
                    expected_codes=codes,
                    truth=truth,
                    duplicate_of=original.id,
                )
            )
            continue

        prof = rng.choice(inactive if scenario == "inactive_vendor" else active)
        v = prof.vendor
        n_lines = rng.randint(1, 5)
        items = rng.sample(prof.catalog, n_lines)
        po_seq += 1
        po_number = f"PO-{po_seq}"
        lines: list[InvoiceLine] = []
        po_lines: list[POLine] = []
        for ln_no, (sku, desc, price) in enumerate(items, start=1):
            if scenario == "high_value":
                price = _money(price * Decimal(str(rng.uniform(8, 20))))
                qty = Decimal(rng.randint(20, 60))
            else:
                qty = Decimal(rng.randint(1, 60))
            po_lines.append(
                POLine(line_no=ln_no, sku=sku, description=desc, quantity=qty, unit_price=price)
            )
            lines.append(InvoiceLine(sku=sku, description=desc, quantity=qty, unit_price=price))

        inv = Invoice(
            invoice_number=f"{prof.inv_prefix}{prof.next_no}",
            vendor_id=v.vendor_id,
            vendor_name=v.name,
            po_number=po_number,
            invoice_date=inv_date,
            currency=v.currency,
            lines=lines,
        )
        prof.next_no += rng.randint(1, 7)
        _finalize(inv, prof.tax_rate)

        # keep non-high-value invoices comfortably below the approval threshold
        while (
            scenario != "high_value"
            and inv.total
            and inv.total >= HIGH_VALUE_THRESHOLD * Decimal("0.8")
        ):
            for ln, pl in zip(inv.lines, po_lines, strict=True):
                ln.quantity = pl.quantity = max(Decimal(1), (ln.quantity / 2).to_integral_value())
            _finalize(inv, prof.tax_rate)
        if scenario == "high_value":
            while inv.total is not None and inv.total < HIGH_VALUE_THRESHOLD:
                for ln, pl in zip(inv.lines, po_lines, strict=True):
                    ln.quantity = pl.quantity = ln.quantity * 2
                _finalize(inv, prof.tax_rate)

        received = {pl.sku: pl.quantity for pl in po_lines}
        po_currency = v.currency
        make_grn = True

        if scenario == "price_variance":
            ln = rng.choice(inv.lines)
            po_price = ln.unit_price
            bumped = _money(po_price * Decimal(str(1 + rng.uniform(0.05, 0.20))))
            # always beyond the absolute tolerance too, so the label is unambiguous
            ln.unit_price = max(bumped, po_price + Decimal("0.75"))
        elif scenario == "within_tolerance":
            ln = rng.choice(inv.lines)
            ln.unit_price = _money(ln.unit_price * Decimal(str(1 + rng.uniform(0.002, 0.015))))
        elif scenario == "short_shipment":
            pl = rng.choice([p for p in po_lines if p.quantity > 1] or po_lines)
            if pl.quantity <= 1:
                pl.quantity = inv.lines[po_lines.index(pl)].quantity = Decimal(4)
            received[pl.sku] = max(
                Decimal(0), pl.quantity - rng.randint(1, int(pl.quantity) - 1 or 1)
            )
        elif scenario == "missing_po":
            inv.po_number = rng.choice([None, f"PO-{rng.randint(100000, 199999)}"])
        elif scenario == "currency_mismatch":
            inv.currency = rng.choice([c for c in ("USD", "EUR", "CAD") if c != v.currency])
        elif scenario == "missing_grn":
            make_grn = False
        elif scenario == "unknown_line":
            others = [c for c in prof.catalog if c[0] not in received]
            sku, desc, price = rng.choice(others)
            inv.lines.append(
                InvoiceLine(
                    sku=sku,
                    description=desc,
                    quantity=Decimal(rng.randint(1, 10)),
                    unit_price=price,
                )
            )
        _finalize(inv, prof.tax_rate)

        if scenario != "missing_po":
            pos.append(
                PurchaseOrder(
                    po_number=po_number, vendor_id=v.vendor_id, currency=po_currency, lines=po_lines
                )
            )
            if make_grn:
                grn_seq += 1
                grns.append(
                    GoodsReceipt(
                        grn_number=f"GRN-{grn_seq}",
                        po_number=po_number,
                        received_date=inv_date - timedelta(days=rng.randint(0, 6)),
                        lines=[GRLine(sku=s, quantity_received=q) for s, q in received.items()],
                    )
                )

        doc = render(inv, layout)
        noise = "none"
        if rng.random() < OCR_NOISE_RATE:
            if rng.random() < OCR_UNRECOVERABLE_SHARE:
                doc, _ = add_unrecoverable_noise(doc, rng)
                noise = "unrecoverable"
            else:
                doc = add_recoverable_noise(doc, rng)
                noise = "recoverable"

        codes = list(SCENARIOS[scenario][1])
        if scenario != "high_value" and inv.total and inv.total >= HIGH_VALUE_THRESHOLD:
            codes.append(ExceptionCode.HIGH_VALUE)
        invoices.append(
            LabeledInvoice(
                id=inv_id,
                document=doc,
                layout=layout,
                scenario=scenario,
                ocr_noise=noise,
                expected_needs_review=bool(codes),
                expected_codes=codes,
                truth=inv,
            )
        )

    return Dataset(
        seed=seed,
        vendors=[p.vendor for p in profiles],
        purchase_orders=pos,
        goods_receipts=grns,
        invoices=invoices,
    )


def write_dataset(ds: Dataset, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    erp = {
        "seed": ds.seed,
        "vendors": [v.model_dump(mode="json") for v in ds.vendors],
        "purchase_orders": [p.model_dump(mode="json") for p in ds.purchase_orders],
        "goods_receipts": [g.model_dump(mode="json") for g in ds.goods_receipts],
    }
    (out_dir / "erp.json").write_text(json.dumps(erp, indent=1))
    with (out_dir / "invoices.jsonl").open("w") as fh:
        for inv in ds.invoices:
            fh.write(inv.model_dump_json() + "\n")
    docs = out_dir / "documents"
    docs.mkdir(exist_ok=True)
    for inv in ds.invoices[:20]:  # a handful of sample documents for humans / API demos
        (docs / f"{inv.id}.txt").write_text(inv.document)


def build_erp(ds: Dataset) -> InMemoryERP:
    """Load a dataset's vendors, POs and goods receipts into a fresh in-memory ERP."""
    return InMemoryERP(ds.vendors, ds.purchase_orders, ds.goods_receipts)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = ap.parse_args(argv)
    ds = generate_dataset(args.n, args.seed)
    write_dataset(ds, args.out)
    by_scenario: dict[str, int] = {}
    for inv in ds.invoices:
        by_scenario[inv.scenario] = by_scenario.get(inv.scenario, 0) + 1
    print(f"wrote {len(ds.invoices)} invoices to {args.out}: {json.dumps(by_scenario)}")


if __name__ == "__main__":
    main()
