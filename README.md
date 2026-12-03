# Invoice-to-Pay Agent

Agentic accounts-payable automation: **document extraction → LLM agent with function calling →
3-way match (PO / goods receipt / invoice) against ERP APIs → touchless approval or human review
with a stated reason**, behind a FastAPI service with a full audit trail.

Built with Azure OpenAI (chat completions + tool calling), Azure AI Document Intelligence
(`prebuilt-invoice`), Python 3.11+, FastAPI and pydantic v2. **Everything also runs offline with
no keys**: a deterministic text extractor stands in for Document Intelligence and a policy agent
drives the same tools as the LLM agent.

## The problem

A mid-size distributor keys about 3,000 invoices a month by hand. Cycle time is about 5 days, and
the business pays late-payment penalties. Most invoices are routine: they match a purchase order
and a goods receipt. The goal is to post those automatically ("touchless") and send only real
exceptions to people, each with a reason they can act on.

## Architecture

```mermaid
flowchart LR
    subgraph Intake
        A[POST /invoices<br/>POST /invoices/upload] --> B{Extractor}
        B -->|keys set| B1[Azure AI Document Intelligence<br/>prebuilt-invoice]
        B -->|offline| B2[Heuristic text/JSON extractor]
    end
    B1 & B2 --> C[Enrich<br/>vendor lookup by name]
    C --> D{Agent}
    D -->|keys set| D1[Azure OpenAI agent<br/>function-calling loop<br/>max-iteration guard]
    D -->|offline| D2[Deterministic policy agent]
    subgraph Tools [Validated tools]
        T1[get_vendor / search_vendor_by_name]
        T2[get_purchase_order]
        T3[get_goods_receipt]
        T4[check_duplicate_invoice]
        T5[run_three_way_match]
        T6[route_to_approver]
    end
    D1 & D2 --> Tools
    Tools <--> ERP[(ERP API<br/>vendors / POs / GRNs / AP ledger)]
    T5 --> M[Pure 3-way match engine<br/>tolerances, line-level, duplicates,<br/>vendor, currency, totals]
    Tools --> G[Policy guardrail<br/>agent may escalate, never relax]
    G -->|no exceptions, below threshold| P[auto_approved]
    G -->|exception or high value| H[pending_review<br/>reason + approver role]
    H --> R[POST /invoices/id/approve or /reject]
    P & H & R --> AU[(Audit trail)]
```

Design choices:

* **The LLM orchestrates; deterministic code decides.** The model chooses which ERP lookups to
  make and writes the explanation. The 3-way match is pure Python, and the routing policy is the
  final authority. If the model tries to auto-approve an invoice the policy flags, the decision
  is overridden and recorded as `…+policy_override`.
* **Tool arguments are validated.** Each tool has a pydantic argument model (`extra="forbid"`),
  and its OpenAI JSON schema is generated from that model. Malformed JSON, unknown tools, missing
  or extra fields, wrong types and illegal decisions come back to the model as structured
  errors, so it can retry instead of crashing. `route_to_approver` refuses to auto-approve before
  `run_three_way_match` has run, and it can only be called once.
* **Fail safe.** The agent loop stops at `AGENT_MAX_ITERATIONS`. If it hits that limit, the model
  never decides, the LLM API errors or the agent crashes, the invoice goes to human review with
  `AGENT_NO_DECISION` and the policy reason. It is never dropped.
* **Every step is recorded.** The audit trail stores receipt, extraction (with confidence and OCR
  warnings), vendor resolution, routing (route, reason, approver role, exception codes, tool-call
  count) and human approve/reject actions. Each record also keeps every tool call.

### Exceptions detected

| Code | Meaning | Routed to |
|---|---|---|
| `PRICE_VARIANCE` | billed unit price > PO price + max(pct, abs) tolerance | purchasing_buyer |
| `QTY_EXCEEDS_RECEIVED` | invoiced qty > received qty (short shipment) | purchasing_buyer |
| `QTY_EXCEEDS_ORDERED` | invoiced qty > ordered qty | purchasing_buyer |
| `LINE_NOT_ON_PO` | SKU billed that is not on the PO | purchasing_buyer |
| `INVALID_LINE` | line missing its quantity or price, or with a negative quantity, price or amount | ap_clerk |
| `MISSING_GOODS_RECEIPT` / `PO_CLOSED` | no GRN posted / PO closed or cancelled | purchasing_buyer |
| `MISSING_PO` | no PO reference, or PO not found | ap_clerk |
| `DUPLICATE_INVOICE` | same vendor and normalised invoice number (`INV-001234` = `1234`), or same vendor + PO + total + date | ap_duplicate_desk |
| `VENDOR_UNKNOWN` / `VENDOR_INACTIVE` / `VENDOR_MISMATCH` | vendor master checks | vendor_master_team |
| `CURRENCY_MISMATCH` | invoice currency differs from the PO | ap_clerk |
| `TOTAL_MISMATCH` | qty × unit price ≠ line amount, lines ≠ subtotal, or subtotal + tax ≠ total | ap_clerk |
| `EXTRACTION_INCOMPLETE` / `LOW_CONFIDENCE` | required field missing, or confidence below threshold | ap_clerk |
| `HIGH_VALUE` | total ≥ `HIGH_VALUE_THRESHOLD` | ap_manager |

All tolerances and thresholds are configurable through environment variables (see
`.env.example`). Under-billing (invoice price below the PO price) is not treated as an exception.

## Project layout

```
src/invoice_agent/
  config.py            settings (pydantic-settings, env / .env)
  logging_config.py    JSON structured logging
  models.py            domain models (invoice, PO, GRN, vendor, match, decision, audit)
  extraction/          extractor interface, Azure DI implementation, offline extractor
  erp/                 ERP client interface, in-memory ERP, HTTP client, mock ERP router
  matching/engine.py   pure 3-way match engine
  routing.py           routing policy + guardrail
  agent/               tool layer (validated), Azure OpenAI agent, offline policy agent
  pipeline.py          extract -> enrich -> agent -> route -> audit; approve / reject
  store.py             invoice repository (in-memory) + audit helper
  api/app.py           FastAPI app
  synthetic/           seeded labeled-dataset generator
  evaluation/          metrics, RPA baseline, evaluation runner
tests/                 138 unit / integration tests
examples/              sample invoice documents for the API
reports/               evaluation output (eval_results.json, eval_report.md)
```

## Setup

Requires Python 3.11 or 3.12. You can use [uv](https://github.com/astral-sh/uv) or plain pip.

```bash
make install            # creates .venv (uv if available) and installs -e ".[dev]"
cp .env.example .env    # optional; leave the Azure values blank to run offline
make test               # pytest
make lint               # ruff check + ruff format --check
```

Without make:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
# or: python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest && .venv/bin/ruff check src tests
```

### Using Azure

Set `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_DEPLOYMENT` (a deployment
that supports tool calling, such as gpt-4o) to turn on the LLM agent. Set `AZURE_DI_ENDPOINT` and
`AZURE_DI_KEY` to turn on Document Intelligence. Once it is on, every document goes to it,
including text uploads (there is no per-content-type fallback to the offline extractor). With `*_MODE=auto` (the
default), each component uses Azure when its credentials are present and the offline version
otherwise. `/health` reports which ones are active.

Document Intelligence's `prebuilt-invoice` model does not return a vendor master ID. The pipeline
resolves the vendor by name against the ERP. If a document carries `VendorTaxId`, the mapping uses
it as the vendor ID and skips the name lookup, so it only helps when your ERP vendor IDs are tax
IDs; otherwise expect `VENDOR_UNKNOWN`. Currency is read from the `InvoiceTotal` currency code;
if that is missing the invoice is flagged `EXTRACTION_INCOMPLETE`.

## Running

```bash
make serve                         # uvicorn on :8000, demo ERP seeded with synthetic data
make docker-build && make docker-run
```

### API examples

```bash
# health
curl localhost:8000/health
# {"status":"ok","version":"0.1.0","extractor":"offline-heuristic","agent":"policy-agent","erp_mode":"memory"}

# upload a raw document (text here; PDFs/images when Azure DI is configured)
curl -X POST "localhost:8000/invoices/upload?filename=pv.txt" \
     -H "content-type: text/plain" --data-binary @examples/price_variance_layout_b.txt
# -> 201 {"id":"inv_…","status":"pending_review",
#         "decision":{"route":"human_review","approver_role":"purchasing_buyer",
#                     "exception_codes":["PRICE_VARIANCE"],
#                     "reason":"Needs human review: SKU-0306: billed unit price 82.67 exceeds PO
#                               price 72.17 by 14.5% (tolerance 2.00% / 0.50 abs)."}, …}

# submit JSON: document text or an already-extracted invoice
curl -X POST localhost:8000/invoices -H "content-type: application/json" \
     -d '{"document_text": "…invoice text…", "filename": "a.txt"}'

# work the review queue
curl "localhost:8000/invoices?status=pending_review"
curl localhost:8000/invoices/inv_abc123
curl localhost:8000/invoices/inv_abc123/audit
curl -X POST localhost:8000/invoices/inv_abc123/approve \
     -H "content-type: application/json" -d '{"approver":"jane.doe","comment":"Price increase agreed"}'
curl -X POST localhost:8000/invoices/inv_abc123/reject \
     -H "content-type: application/json" -d '{"approver":"jane.doe","reason":"Vendor to re-issue"}'

# mock ERP
curl localhost:8000/erp/purchase-orders/PO-450009
curl "localhost:8000/erp/goods-receipts?po_number=PO-450009"
```

Error handling: 400 for an empty upload, 404 for an unknown invoice, 409 for an illegal state transition (for example,
approving an auto-approved invoice), 422 for validation errors and unreadable documents (the
failed record is kept for audit and its id is returned), 413 for uploads over 10 MB. An ERP outage during processing also surfaces as 422 (not 503),
with the failed record kept. Every
response has an `x-request-id` header. Interactive docs are at `/docs`.

## Synthetic data and evaluation

```bash
make data   # writes data/synthetic/{erp.json, invoices.jsonl, documents/}
make eval   # writes reports/eval_results.json and reports/eval_report.md
```

The generator (seeded and reproducible) creates 30 vendors (2 blocked; USD, EUR and CAD), POs,
goods receipts and **400 labeled invoices**. Each invoice is rendered as text in one of three
vendor layouts. Layout C has no vendor ID, uses long-form dates and puts ISO currency codes on the
amounts. The generator injects these scenarios: price variance, price changes within tolerance,
short shipment, missing or unknown PO, duplicates with reformatted invoice numbers, currency
mismatch, inactive vendor, missing goods receipt, an unknown line, and high value. **12% of
documents get OCR noise.** About 70% of the noise is recoverable (O/0, l/1, S/5 confusions). The
rest is unrecoverable: a dropped PO line, transposed digits in the total, or a dropped line item.

The **RPA baseline** works like a typical template bot. It knows one layout and uses exact labels,
with no OCR correction. It requires exact price and quantity matches and catches only
exact-string duplicates. Every failure is handed to a person as "rule failed", with no reason.

### Results (synthetic data, n=400, seed=7)

> **These numbers come from synthetic data and are not production results.** They were produced
> by `make eval` with the offline extractor and the deterministic policy agent, with no Azure
> calls. The full report is in [`reports/eval_report.md`](reports/eval_report.md).

| Metric | Agentic pipeline | RPA baseline |
|---|---|---|
| Field accuracy (9 fields, all invoices) | **99.7%** | 51.5% |
| Touchless rate | **55.0%** (220/400) | 26.8% |
| Exception-routing precision | **96.7%** | 57.7% |
| Exception-routing recall | **100.0%** | 97.1% |
| False auto-approvals (needed review) | **0** | 5 (missed reformatted duplicates) |
| Auto-approved with a wrong total | **0** | 3 |
| Simulated mean cycle time | **0.64 days** | 1.42 days |
| Simulated p90 cycle time | 1.6 days | 3.27 days |

Notes on these numbers:

* **Maximum touchless rate.** 174 of the 400 invoices are labeled as needing review, so the most
  any system could reach here is 56.5% touchless. The pipeline's 6 false positives (2.7% of the
  226 labeled-touchless invoices) are all invoices with unrecoverable OCR damage (3 transposed totals and 2 dropped
  item rows, caught as `TOTAL_MISMATCH`, and 1 dropped PO line, caught as `MISSING_PO`). Sending those to a person is the intended conservative behavior.
* **Field accuracy is optimistic.** I wrote the offline extractor and the document generator
  together, so near-perfect extraction on clean and recoverably-noisy text is expected. Accuracy
  falls to 90.5% on documents with unrecoverable noise. The 99.7% says nothing about Azure
  Document Intelligence on real scanned invoices. Measuring that needs a labeled sample of real
  documents.
* **Cycle time is simulated.** It comes from stated queueing assumptions (see
  `CycleTimeModel`), not from measurement. Under the same assumptions, the manual status quo
  averages 5.04 days.
* **The LLM agent was not evaluated.** The evaluation uses the deterministic policy agent, so it
  is reproducible and needs no keys. `python -m invoice_agent.evaluation.run --agent llm` runs the
  same benchmark through Azure OpenAI once credentials are set. Because of the guardrail, the LLM
  can only add escalations. It cannot lower recall.

The original pilot set three targets: about 96% field accuracy, about 72% touchless, and a
cycle time under 1 day. **They are targets, not results from this repository.** The synthetic
benchmark's label mix caps touchless at 56.5%, so it cannot test the 72% target.

## Recommended phased rollout

1. **Shadow mode (4–6 weeks).** Run the pipeline next to the manual process on live invoices. Do
   not post anything. Hand-label a stratified sample and measure field accuracy, routing
   precision and recall, and false auto-approvals against what AP actually did. Tune the
   tolerances and the confidence threshold.
2. **Assisted mode.** Pre-fill the AP clerk's screen with the extracted fields, the match result
   and the reason. Clerks still click approve. Track how often they override.
3. **Limited touchless.** Turn on auto-approval for vendors with clean history and invoices below
   a low value cap (for example $5k). Keep the duplicate and vendor-master checks strict. Audit
   a random sample of touchless invoices every week.
4. **Scale.** Raise the cap and widen vendor coverage as long as false auto-approvals stay at
   zero in audits. Add vendor-specific Document Intelligence custom models for the
   highest-volume layouts.

## Known limitations

* **Storage.** The invoice store and the mock ERP are in memory, so state is lost on restart. Use
  a database-backed `InvoiceStore` and a real ERP client (implementing the `ERPClient`
  protocol) in production.
* **Partial invoicing.** Several invoices billed against one PO are not checked against
  quantities already invoiced. Only receipts and the PO quantity are checked.
* **Offline extractor.** It is a heuristic parser for text and JSON, not OCR. PDFs and images
  need Azure Document Intelligence.
* **No live Azure tests.** The Azure DI field mapping and the LLM tool loop are tested with fakes
  and scripted responses.
* **No auth.** There is no authentication or authorization on the API, and no
  segregation-of-duties checks on approvers. Put it behind your identity provider.
* **Currency.** There is no FX conversion. A currency mismatch is always an exception.
