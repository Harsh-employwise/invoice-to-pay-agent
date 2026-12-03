# Invoice-to-Pay Agent: Playbook

This playbook covers the `invoice-to-pay-agent` repository in full: what it does, how it is built,
how every rule works, how to set it up, run it, test it, deploy it, and what its numbers do and do
not prove.

Every statement here was checked against the source code, configuration, tests and `reports/` in
this repository. Commands and API responses were captured from real runs on Python 3.12.14 using
the project's `.venv`, on 2026-12-03. File references use `path:line` and point to the current code.

> **Honesty note.** All evaluation numbers in this repository come from a **synthetic, seeded
> dataset** run through the **offline extractor and the deterministic policy agent**. No Azure
> service was called. They are not production results. Section 12 maps each resume claim to what the
> repository actually measures.

---

## Table of contents

1. [Executive summary and business problem](#1-executive-summary-and-business-problem)
2. [Architecture](#2-architecture)
3. [End-to-end data flow and invoice state machine](#3-end-to-end-data-flow-and-invoice-state-machine)
4. [Domain logic in depth](#4-domain-logic-in-depth)
5. [The agent](#5-the-agent)
6. [Setup](#6-setup)
7. [Running: Make, CLI and API](#7-running-make-cli-and-api)
8. [Synthetic data and evaluation methodology](#8-synthetic-data-and-evaluation-methodology)
9. [Testing and QA](#9-testing-and-qa)
10. [Deployment and operations runbook](#10-deployment-and-operations-runbook)
11. [Security, limitations, known issues and roadmap](#11-security-limitations-known-issues-and-roadmap)
12. [Resume to repository mapping and interview prep](#12-resume-to-repository-mapping-and-interview-prep)
- [Appendix A: README versus code discrepancies](#appendix-a-readme-versus-code-discrepancies)
- [Appendix B: Quick reference card](#appendix-b-quick-reference-card)

---

## 1. Executive summary and business problem

### 1.1 What the system does

The Invoice-to-Pay Agent automates the accounts-payable (AP) decision for supplier invoices:

1. **Extract** structured fields from an invoice document. It uses Azure AI Document Intelligence
   `prebuilt-invoice` when configured, or an offline heuristic text/JSON parser otherwise.
2. **Enrich** the invoice: if there is no vendor ID, look up the vendor by name in the ERP.
3. **Orchestrate** with an agent: either an Azure OpenAI function-calling agent or a deterministic
   policy agent. The agent calls validated tools against the ERP (vendor, PO, goods receipts,
   duplicate check, 3-way match).
4. **Match** with a pure-Python 3-way match engine (PO vs goods receipt vs invoice) that applies
   configurable tolerances.
5. **Route** the invoice. It is either **auto-approved** (touchless) or sent to **human review**
   with a plain-English reason, exception codes and an approver role. A policy guardrail ensures
   that the LLM can escalate an invoice but can never relax the policy decision.
6. **Audit** every step: receipt, extraction, vendor resolution, routing and human approve/reject,
   plus every tool call the agent made.

All of this sits behind a FastAPI service (`src/invoice_agent/api/app.py`). There is also a mock
ERP REST API, a seeded synthetic data generator, and an evaluation harness that compares the
pipeline with a rule-based "RPA bot" baseline.

### 1.2 Business context (AP)

The README states the motivating scenario: a mid-size distributor keys about 3,000 invoices a
month by hand, with a cycle time of about 5 days and late-payment penalties. That scenario is
narrative context, not data in the repository. The design goal is to post routine invoices (those
that match a PO and a goods receipt) automatically and send only real exceptions to people, each
with an actionable reason.

Key AP concepts used throughout:

| Term | Meaning in this repo |
|---|---|
| PO (purchase order) | `PurchaseOrder` with lines (`sku`, `quantity`, `unit_price`), `currency`, `status`, `vendor_id` (`models.py:70`) |
| GRN (goods receipt note) | `GoodsReceipt` with `quantity_received` per SKU (`models.py:83`) |
| 3-way match | Invoice lines checked against PO price/quantity and received quantity (`matching/engine.py:200`) |
| Touchless | The invoice is auto-approved with no human touch (`InvoiceStatus.AUTO_APPROVED`) |
| AP ledger / posted invoices | `PostedInvoice` records used for duplicate detection (`models.py:90`) |
| Exception | A `MatchIssue` with an `ExceptionCode` (`models.py:104`) |

### 1.3 KPIs the repo measures

These are defined in `src/invoice_agent/evaluation/metrics.py` and `run.py`:

| KPI | Definition in code |
|---|---|
| Field accuracy | Share of 9 fields (`invoice_number, vendor_id, po_number, invoice_date, currency, subtotal, tax, total, line_items`) equal to ground truth, over all invoices |
| Touchless rate | Share of invoices with status `auto_approved` |
| Exception-routing precision / recall / F1 | Positive class = "needs human review" |
| False auto-approvals | Invoices labeled as needing review that were auto-approved |
| Auto-approved with wrong total | Auto-approved invoices whose extracted total differs from the truth |
| Exception-code recall | For each expected code, the share of invoices where that code appears in the decision |
| Simulated cycle time | Mean / median / p90 days from an explicit queueing model (not measured) |
| Avg tool calls per invoice | Tool calls recorded per invoice (5.96 in the shipped report) |

### 1.4 Headline results (synthetic, n=400, seed=7)

Regenerated during this review with `python -m invoice_agent.evaluation.run --n 400 --seed 7`. The
output matched `reports/eval_report.md` exactly, apart from the timestamp.

| Metric | Agentic pipeline | RPA baseline |
|---|---|---|
| Field accuracy (all 9 fields) | 99.7% | 51.5% |
| Touchless rate | 55.0% (220/400) | 26.8% (107/400) |
| Routing precision | 96.7% | 57.7% |
| Routing recall | 100.0% | 97.1% |
| False auto-approvals | 0 | 5 |
| Auto-approved with wrong total | 0 | 3 |
| Simulated mean cycle time | 0.64 days | 1.42 days |
| Simulated p90 cycle time | 1.6 days | 3.27 days |

Manual status quo (assumed, not measured): mean 5.04 days, p90 11.0 days.

---

## 2. Architecture

### 2.1 Component diagram

```mermaid
flowchart LR
    subgraph API["FastAPI service (api/app.py)"]
        UP["POST /invoices/upload<br/>raw bytes"]
        SUB["POST /invoices<br/>document_text or invoice JSON"]
        Q["GET /invoices, /invoices/{id}, /audit"]
        APR["POST /invoices/{id}/approve | reject"]
        H["GET /health"]
        MW["middleware: x-request-id,<br/>http_request log, 500 handler"]
    end

    subgraph PIPE["InvoiceProcessor (pipeline.py)"]
        EXT{"build_extractor()"}
        ENR["_enrich: vendor by name"]
        AG{"build_agent()"}
        GR["enforce_policy (routing.py)"]
        REG["_register: AP ledger"]
    end

    EXT -->|"azure mode / auto + DI keys"| DI["AzureDocumentIntelligenceExtractor<br/>prebuilt-invoice"]
    EXT -->|"offline / auto without keys"| OFF["OfflineExtractor<br/>text + JSON heuristics"]
    AG -->|"llm / auto + AOAI keys"| LLM["LLMAgent<br/>Azure OpenAI tool calling"]
    AG -->|"policy / auto without keys"| POL["PolicyAgent<br/>deterministic"]

    subgraph TOOLS["ToolExecutor (agent/tools.py)"]
        T1[get_vendor]
        T2[search_vendor_by_name]
        T3[get_purchase_order]
        T4[get_goods_receipt]
        T5[check_duplicate_invoice]
        T6[run_three_way_match]
        T7[route_to_approver]
    end

    LLM --> TOOLS
    POL --> TOOLS
    T6 --> ME["three_way_match()<br/>matching/engine.py"]
    T6 --> RP["decide_route()<br/>routing.py"]
    TOOLS <--> ERPC{"ERPClient protocol"}
    ERPC -->|"ERP_MODE=memory"| MEM[("InMemoryERP")]
    ERPC -->|"ERP_MODE=http"| HTTP["HttpERPClient"] --> MOCK["/erp mock router<br/>erp/mock_api.py"] --> MEM
    PIPE --> STORE[("InvoiceStore<br/>in-memory + audit")]
    UP & SUB --> PIPE
    Q & APR --> PIPE
```

### 2.2 Sequence diagram: processing one invoice

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as FastAPI
    participant P as InvoiceProcessor
    participant X as Extractor
    participant E as ERP
    participant G as Agent (LLM or policy)
    participant T as ToolExecutor
    participant S as InvoiceStore

    C->>A: POST /invoices/upload (bytes, content-type)
    A->>A: reject empty (400) / >10 MB (413)
    A->>P: process(body, ctype, filename) in threadpool
    P->>P: new record inv_xxxxxxxxxxxx, status=received, audit "received"
    P->>X: extract(document, content_type)
    alt ExtractionError or unexpected exception
        P->>S: status=failed, audit "failed"
        A-->>C: 422 {message, invoice_id}
    end
    X-->>P: ExtractionResult (invoice, field_confidence, warnings)
    P->>P: audit "extracted"
    opt no vendor_id but vendor_name
        P->>E: find_vendor_by_name
        P->>P: set vendor_id, audit "vendor_resolved_by_name"
    end
    P->>G: run(executor)
    loop tool calls (policy: fixed sequence; LLM: up to AGENT_MAX_ITERATIONS turns)
        G->>T: execute(name, args)
        T->>T: validate args (pydantic, extra=forbid)
        T->>E: ERP lookups
        T-->>G: result or structured error
    end
    G->>T: route_to_approver(decision, reason, approver_role)
    P->>T: compute_match() if the agent never ran it
    P->>P: policy = decide_route(...)
    P->>P: proposed = agent decision, or AGENT_NO_DECISION fallback
    P->>P: decision = enforce_policy(proposed, policy)
    P->>P: status = auto_approved or pending_review, audit "routed"
    P->>E: register_invoice (AP ledger, for duplicate detection)
    P->>S: save(record)
    A-->>C: 201 InvoiceRecord
```

### 2.3 Module and file inventory

Source totals: 3,646 lines in `src/` and 1,541 lines in `tests/` (`wc -l`).

| Path | Lines | Responsibility |
|---|---|---|
| `src/invoice_agent/__init__.py` | 3 | Package docstring, `__version__ = "0.1.0"` |
| `src/invoice_agent/config.py` | 61 | `Settings` (pydantic-settings; env vars and `.env`), `get_settings()` cached with `lru_cache` |
| `src/invoice_agent/logging_config.py` | 43 | `JsonFormatter` (one JSON object per line, includes `extra=` fields), `configure_logging()` |
| `src/invoice_agent/models.py` | 203 | Domain models: `Invoice`, `InvoiceLine`, `ExtractionResult`, `Vendor`, `PurchaseOrder`, `POLine`, `GoodsReceipt`, `GRLine`, `PostedInvoice`, `ExceptionCode`, `MatchIssue`, `LineMatch`, `MatchResult`, `Route`, `RoutingDecision`, `InvoiceStatus`, `AuditEvent`, `ToolCallRecord`, `InvoiceRecord` |
| `src/invoice_agent/store.py` | 37 | `InvoiceStore`: thread-safe in-memory dict (RLock), deep copies on read, list sorted by `created_at`, static `audit()` helper |
| `src/invoice_agent/routing.py` | 145 | `REQUIRED_FIELDS`, approver mapping, `extraction_issues`, `approver_for`, `decide_route`, `enforce_policy` |
| `src/invoice_agent/pipeline.py` | 223 | `InvoiceProcessor`: `process`, `approve`, `reject`, `get`, `_enrich`, `_register`, `_fail`; `InvoiceNotFound`, `InvalidTransition` |
| `src/invoice_agent/matching/engine.py` | 398 | `Tolerances`, `normalize_invoice_number`, `find_duplicates`, `check_totals`, `check_lines`, `three_way_match` |
| `src/invoice_agent/matching/__init__.py` | 15 | Re-exports |
| `src/invoice_agent/agent/tools.py` | 288 | Tool argument models, `Tool` (JSON schema), `ToolContext`, `ToolExecutor` (7 tools, validation, call recording) |
| `src/invoice_agent/agent/llm_agent.py` | 144 | `SYSTEM_PROMPT`, `NUDGE`, `build_azure_openai_client`, `LLMAgent` loop |
| `src/invoice_agent/agent/policy_agent.py` | 37 | `PolicyAgent`: deterministic tool sequence |
| `src/invoice_agent/agent/__init__.py` | 39 | `Agent` protocol, `build_agent(settings)` |
| `src/invoice_agent/extraction/base.py` | 20 | `ExtractionError`, `InvoiceExtractor` protocol |
| `src/invoice_agent/extraction/offline.py` | 249 | `OfflineExtractor` (JSON and text layouts, OCR fixes), `parse_amount`, `parse_date` |
| `src/invoice_agent/extraction/azure_di.py` | 128 | `map_invoice_document` (DI field mapping), `AzureDocumentIntelligenceExtractor` |
| `src/invoice_agent/extraction/__init__.py` | 25 | `build_extractor(settings)` |
| `src/invoice_agent/erp/base.py` | 30 | `ERPError`, `ERPClient` protocol, `normalize_name` |
| `src/invoice_agent/erp/memory.py` | 84 | `InMemoryERP` (thread-safe; includes `unregister_invoice`, `list_vendors`) |
| `src/invoice_agent/erp/http.py` | 70 | `HttpERPClient` (httpx, timeout 10 s, 2 transport retries, URL-encoded path ids) |
| `src/invoice_agent/erp/mock_api.py` | 48 | `/erp` FastAPI router over an `InMemoryERP` |
| `src/invoice_agent/api/app.py` | 216 | `create_app`, `app_factory`, request models, routes, middleware, error handlers |
| `src/invoice_agent/synthetic/generator.py` | 585 | Seeded dataset generator, three layouts, OCR noise, `write_dataset`, `build_erp`, CLI |
| `src/invoice_agent/evaluation/metrics.py` | 101 | `FIELDS`, `field_matches`, `CycleTimeModel`, `summarize_cycle`, `routing_metrics` |
| `src/invoice_agent/evaluation/baseline.py` | 128 | `RPABaseline` (template extractor + zero-tolerance rules) |
| `src/invoice_agent/evaluation/run.py` | 320 | `evaluate`, `render_markdown`, CLI `main` |
| `tests/*.py` | 1,541 | 138 tests (Section 9) |
| `examples/*.txt` | 4 files | Sample documents for the API (Section 7.5) |
| `reports/eval_results.json`, `reports/eval_report.md` | n/a | Evaluation output for n=400, seed=7 |
| `data/synthetic/` | n/a | Output of `make data` (`erp.json`, `invoices.jsonl`, `documents/SYN-0001..0020.txt`). Ignored by `.gitignore` |
| `Makefile`, `Dockerfile`, `.dockerignore`, `.env.example`, `.github/workflows/ci.yml`, `pyproject.toml` | n/a | Build, run, CI, configuration |

### 2.4 Design principles (as implemented)

1. **The LLM orchestrates; deterministic code decides.** The match is pure Python. `decide_route`
   is the policy. `enforce_policy` overrides any agent auto-approval that the policy would send to
   review (`routing.py:125`).
2. **Tool arguments are validated.** Each tool has a pydantic model with `extra="forbid"` and
   `str_strip_whitespace=True` (`tools.py:34`). Errors come back to the model as data, not as
   exceptions.
3. **Fail safe.** If the agent crashes, the LLM API errors, the iteration limit is hit, or the
   model never decides, the invoice goes to human review with `AGENT_NO_DECISION`
   (`pipeline.py:104`). Extraction failures and ERP outages are stored as `failed` records, not
   dropped.
4. **Pluggable edges.** `InvoiceExtractor` and `ERPClient` are `Protocol`s, so a database store or
   real ERP client can be swapped in.

---

## 3. End-to-end data flow and invoice state machine

### 3.1 Data flow (`InvoiceProcessor.process`, `pipeline.py:56`)

| Step | Code | Audit action (actor) | Notes |
|---|---|---|---|
| 1. Create record | `pipeline.py:63` | `received` (`system`), detail `content_type`, `bytes` | id = `inv_` + 12 hex chars of a uuid4, unless `invoice_id` is passed (the evaluation passes `SYN-xxxx`) |
| 2. Extract | `pipeline.py:72` | `extracted` (extractor name), detail `min_confidence` (3 dp), `warnings` | `ExtractionError` gives `failed` with "extraction failed: ...". Any other exception gives "extraction failed unexpectedly: <ExceptionType>" |
| 3. Enrich | `_enrich`, `pipeline.py:184` | `vendor_resolved_by_name` (`system`), detail `vendor_id` | Only when `vendor_id` is empty and `vendor_name` is present. Sets `field_confidence["vendor_id"] = min(conf(vendor_name) or 0.9, 0.9)` |
| 4. Agent | `pipeline.py:90` | `agent_error` (agent name), only if the agent raises a non-ERP exception | A new `ToolExecutor` is bound to this invoice |
| 5. Ensure match | `pipeline.py:98` | n/a | If the agent never ran `run_three_way_match`, the pipeline runs `compute_match()` itself |
| 6. Policy | `pipeline.py:100` | n/a | `decide_route(extraction, match, HIGH_VALUE_THRESHOLD, MIN_EXTRACTION_CONFIDENCE)` |
| 7. Fallback | `pipeline.py:104` | n/a | No agent decision: `human_review`, codes `[AGENT_NO_DECISION, *policy codes]`, role = policy role or `ap_clerk`, reason "Agent did not reach a routing decision. " + policy reason |
| 8. Guardrail | `enforce_policy`, `pipeline.py:111` | n/a | See Section 5.6 |
| 9. Persist decision | `pipeline.py:113` | `routed` (`decided_by`), detail `route, reason, approver_role, exception_codes, tool_calls` | `tool_calls` is the count. The full list is in `record.tool_calls` |
| 10. Register in ledger | `_register`, `pipeline.py:198` | n/a | Only if `vendor_id` and `invoice_number` exist. An `ERPError` here is logged as `ledger_register_failed` and otherwise ignored |
| 11. Save and log | `pipeline.py:133` | n/a | Log line `invoice_processed` with `invoice_id, status, route, exception_codes, agent` |

An `ERPError` raised during enrichment, the fallback match, or the policy step gives a `failed`
record with "ERP unavailable: ...". Inside tools, ERP errors are caught and returned to the agent as
`{"error": "ERP unavailable: ..."}` (`tools.py:195`).

Every routed invoice is registered in the ledger, whether it was auto-approved or sent to review.
So a re-submission is flagged as a duplicate even while the first copy is still pending.

### 3.2 Statuses (`InvoiceStatus`, `models.py:168`)

| Status | Meaning | Terminal? |
|---|---|---|
| `received` | Transient, in-process only. The record is not saved in this state, so the API never returns it | No |
| `failed` | Extraction failed, or the ERP was unavailable. `error` holds the message | Yes |
| `auto_approved` | Touchless: the policy found no issues and the agent proposed auto-approve | Yes |
| `pending_review` | Waiting for a human, with a reason, codes and an approver role | No |
| `approved` | A human approved it (`/approve`) | Yes |
| `rejected` | A human rejected it (`/reject`). With `InMemoryERP` the invoice is also removed from the ledger | Yes |

### 3.3 State machine (legal transitions)

```mermaid
stateDiagram-v2
    [*] --> received: process()
    received --> failed: ExtractionError / extractor crash / ERPError
    received --> auto_approved: final decision = auto_approve
    received --> pending_review: final decision = human_review
    pending_review --> approved: POST /approve (approver, comment?)
    pending_review --> rejected: POST /reject (approver, reason)
    failed --> [*]
    auto_approved --> [*]
    approved --> [*]
    rejected --> [*]
```

* Approve and reject are allowed **only** from `pending_review` (`_pending`, `pipeline.py:175`).
  Anything else raises `InvalidTransition`, which the API maps to **409**. Both run under
  `_transition_lock`, so two concurrent approvals cannot both succeed.
* An unknown id raises `InvoiceNotFound`, which the API maps to **404**.
* There is no transition out of `auto_approved`, and no "post to ERP" or "pay" step. The system
  records a decision; it does not execute payment.

---

## 4. Domain logic in depth

### 4.1 Extraction fields

`Invoice` (`models.py:28`): `invoice_number, vendor_id, vendor_name, po_number, invoice_date,
currency, subtotal, tax, total, lines[]`. Each `InvoiceLine` has `sku, description, quantity,
unit_price, amount`. Money and quantities are `Decimal`. All fields are optional, so extraction can
be partial.

`ExtractionResult` adds `field_confidence: dict[str, float]`, `extractor`, `warnings`, and the
property `min_confidence` (0.0 when there are no confidences).

#### Offline extractor (`extraction/offline.py`)

* **Input.** The bytes must decode as UTF-8, otherwise `ExtractionError` "Offline extractor only
  supports UTF-8 text or JSON documents; configure Azure Document Intelligence for PDFs/images."
* **JSON path.** Used if `content_type == "application/json"` or the text starts with `{`. The
  payload is validated as `Invoice`. Every non-empty field gets confidence 1.0, plus `line_items`
  1.0 when there are lines. `JSONDecodeError`, `ValidationError` and `RecursionError` become
  `ExtractionError("Invalid invoice JSON: ...")`.
* **Text path.** Reads `Label: value` lines. The first matching label synonym wins:

| Field | Label regexes (case-insensitive, followed by `:` or `#`) |
|---|---|
| invoice_number | `invoice\s*(?:no\.?\|number\|#)`, `bill\s*number`, `invoice\s*id` |
| vendor_id | `vendor\s*id`, `supplier\s*(?:id\|code)`, `vendor\s*code` |
| vendor_name | `vendor(?:\s*name)?`, `supplier(?:\s*name)?`, `from` |
| po_number | `p\.?o\.?\s*(?:number\|no\.?\|#)`, `customer\s*po`, `purchase\s*order(?:\s*ref(?:erence)?)?` |
| invoice_date | `invoice\s*date`, `date\s*of\s*issue`, `date` |
| currency | `currency`. Also taken from `Amount Due (XXX)`, else a 3-letter code in the total, else `$`→USD, `€`→EUR, `£`→GBP |
| subtotal | `sub\s*-?total`, `net\s*amount` |
| tax | `tax(...%)?`, `vat`, `sales\s*tax` |
| total | `total\s*due`, `amount\s*due(\(XXX\))?`, `invoice\s*total`, `total` |

* **Line rows.** Two formats:
  * pipe rows: `SKU | desc | qty | price | amount`
  * "at" rows: `SKU  desc  xQTY @ PRICE = AMOUNT`

  A header row whose SKU is `SKU` is skipped.
* **Dates.** `%Y-%m-%d`, `%d/%m/%Y`, `%B %d, %Y`, `%b %d, %Y`, `%d %B %Y`, `%d-%b-%Y`. If none of
  these parse, OCR digit fixes are applied and the formats are tried again.
* **Amounts** (`parse_amount`). Currency symbols, 3-letter codes, commas and spaces are stripped.
  OCR map `O/o→0`, `l/I→1`, `S→5`. Non-finite values (`NaN`, `Infinity`) are rejected (a QA fix).
* **Identifiers** (`_normalize_identifier`). OCR fixes are applied to the part after the prefix,
  but only if the result is all digits (`PO-45O123` → `PO-450123`; `SKU-A` is left alone).
* **Confidence.** `CLEAN = 0.95`, `CORRECTED = 0.80` for fields where an OCR correction was applied.
  Each correction adds the warning `"OCR correction applied to <field>"`.

#### Azure Document Intelligence extractor (`extraction/azure_di.py`)

* Calls `begin_analyze_document(model_id, body=document, content_type="application/octet-stream")`
  and uses `result.documents[0]`. It ignores the request's content type and always sends
  octet-stream. Any SDK error, or a result with no documents, becomes `ExtractionError`.
* Field mapping (`_HEADER_FIELDS`):

| DI field | Invoice attribute |
|---|---|
| `InvoiceId` | `invoice_number` |
| `VendorName` | `vendor_name` |
| `PurchaseOrder` | `po_number` |
| `InvoiceDate` | `invoice_date` |
| `SubTotal` | `subtotal` |
| `TotalTax` | `tax` |
| `InvoiceTotal` | `total`. Its `value_currency.currency_code` sets `currency`, with the same confidence as `total` |
| `VendorTaxId` (param `vendor_id_field`) | `vendor_id` |
| `Items[].ProductCode / Description / Quantity / UnitPrice / Amount` | line `sku / description / quantity / unit_price / amount`. `line_items` confidence = min of the item confidences |

* **Watch out:** the currency comes **only** from the currency code on `InvoiceTotal`. If DI does
  not return one, `currency` is missing and the invoice gets `EXTRACTION_INCOMPLETE`.
* **Watch out:** if `VendorTaxId` is present, `vendor_id` is set to the tax ID and enrichment by
  name is skipped (`_enrich` returns early when `vendor_id` is set). Unless your ERP keys vendors by
  tax ID, this produces `VENDOR_UNKNOWN`. `vendor_id_field` is a function parameter and is not
  exposed as an environment variable.

### 4.2 Required fields and confidence (`routing.extraction_issues`)

* `REQUIRED_FIELDS = ("invoice_number", "vendor_id", "total", "currency")`, plus at least one line.
  If any are missing, the invoice gets `EXTRACTION_INCOMPLETE` with a list of the missing fields.
* `LOW_CONFIDENCE` applies to any field with confidence < `MIN_EXTRACTION_CONFIDENCE` (default
  0.70) that is not already listed as missing.
* With the offline extractor, the lowest confidence it emits is 0.80. So `LOW_CONFIDENCE` never
  fires offline at the default threshold. It is meant for Azure DI confidences. (Verified: an OCR
  corrected total gives confidence 0.8 and the invoice is still auto-approved.)
* `po_number` is not a required field. A missing PO is reported as `MISSING_PO` by the match.

### 4.3 3-way match rules (`three_way_match`, `engine.py:200`)

The engine collects **every** issue, not just the first. The order of checks:

1. **Vendor.** `vendor is None` → `VENDOR_UNKNOWN`. Inactive vendor → `VENDOR_INACTIVE`.
2. **Duplicates.** `find_duplicates(...)` → `DUPLICATE_INVOICE` with `details.duplicate_refs`.
3. **Header arithmetic** (`check_totals`). Skipped when there are no lines or no total.
   * `lines_sum` = sum of line amounts. When a line has no amount, qty × price rounded to cents is
     used instead (0 if that is also impossible).
   * `subtotal` is the extracted subtotal, or `lines_sum` when none was extracted. `tax` is the
     extracted tax, or 0.
   * `|lines_sum - subtotal| > TOTAL_TOLERANCE_ABS` → `TOTAL_MISMATCH`.
   * `|subtotal + tax - total| > TOTAL_TOLERANCE_ABS` → `TOTAL_MISMATCH`.
4. **Per-line sanity** (`check_lines`, added by the QA pass):
   * Quantity missing, or both unit price and amount missing → `INVALID_LINE` ("missing its
     quantity or price").
   * Any negative quantity, unit price or amount → `INVALID_LINE` ("credit lines need manual
     handling").
   * If both unit price and amount are present: `|qty × unit_price − amount| > max(TOTAL_TOLERANCE_ABS,
     qty × 0.005)` → `TOTAL_MISMATCH`.
5. **PO lookup.** No PO → `MISSING_PO`. The message is "Invoice does not reference a purchase
   order." or "Purchase order X was not found in the ERP." **The match returns early here**, so the
   PO, receipt and line checks below do not run.
6. **PO status.** `closed` or `cancelled` (case-insensitive) → `PO_CLOSED`.
7. **Vendor vs PO.** The invoice vendor differs from the PO vendor → `VENDOR_MISMATCH`.
8. **Currency.** The invoice currency differs from the PO currency (case-insensitive) →
   `CURRENCY_MISMATCH`. There is no FX conversion.
9. **Goods receipt.** Received quantities are summed per SKU across all GRNs. No GRNs at all →
   `MISSING_GOODS_RECEIPT`.
10. **Line-level match, aggregated by SKU:**
    * PO side: ordered quantity is **summed** per SKU. The price is the **lowest** PO price for that
      SKU (a QA fix).
    * Invoice side: quantity is summed per SKU (missing SKU → key `<missing sku>`). The price is
      the **highest** effective unit price billed. The effective price is `unit_price`, or
      `amount / quantity` rounded to 4 dp when the price column is missing (a QA fix).
    * SKU not on the PO → `LINE_NOT_ON_PO`.
    * `price − po_price > price_allowance(po_price)` → `PRICE_VARIANCE`. The message includes the
      % over the PO price. When the PO price is 0, the percentage is reported as 100.0 instead of
      dividing by zero (a QA fix).
    * `qty > ordered × (1 + QTY_TOLERANCE_PCT)` → `QTY_EXCEEDS_ORDERED`.
    * If any receipts exist and `qty > received × (1 + QTY_TOLERANCE_PCT)` → `QTY_EXCEEDS_RECEIVED`
      ("short shipment").
    * Each SKU yields a `LineMatch` (invoiced, ordered and received qty, invoiced and PO price,
      `matched`).
11. `matched = not issues`.

**Under-billing is not an exception.** Only billing above the PO price plus the allowance is
flagged.

### 4.4 Tolerances and thresholds (all defaults verified in `config.py`)

| Setting (env var) | Default | Used in | Effect |
|---|---|---|---|
| `PRICE_TOLERANCE_PCT` | `0.02` | `Tolerances.price_allowance` | Allowed unit-price overage = `max(po_price × pct, abs)` |
| `PRICE_TOLERANCE_ABS` | `0.50` | same | Per-unit absolute floor. Examples: PO 20.00 → 0.50 allowed; PO 100.00 → 2.00 allowed (verified) |
| `QTY_TOLERANCE_PCT` | `0.00` | qty checks | Invoiced qty may not exceed ordered or received × (1 + pct) |
| `TOTAL_TOLERANCE_ABS` | `1.00` | `check_totals`, `check_lines` | Header rounding allowance. Line arithmetic allows `max(1.00, qty × 0.005)` |
| `HIGH_VALUE_THRESHOLD` | `25000` | `decide_route` | `total >= threshold` → `HIGH_VALUE` (in the invoice currency; no FX) |
| `MIN_EXTRACTION_CONFIDENCE` | `0.70` (0 to 1) | `extraction_issues` | Below → `LOW_CONFIDENCE` |
| `AGENT_MAX_ITERATIONS` | `8` (1 to 50) | `LLMAgent` | Maximum model turns |
| Per-turn tool-call cap | `8` | `LLMAgent.max_tool_calls_per_turn` | Constructor argument only. **Not** an env var |
| Offline confidences | 0.95 clean / 0.80 corrected | `offline.py:26-27` | Constants |
| Upload size limit | 10 MB (`10 * 1024 * 1024`) | `api/app.py:28` | Constant, gives 413 |
| `document_text` max | 1,000,000 chars | `SubmitInvoiceRequest` | 422 if exceeded |

### 4.5 Exception codes, triggers and approver routing

Approver roles are assigned by **priority**: the first matching group wins (`routing.py:24`). For
example, `HIGH_VALUE` with `PRICE_VARIANCE` goes to `purchasing_buyer`, and `DUPLICATE_INVOICE`
with `VENDOR_INACTIVE` goes to `ap_duplicate_desk` (both verified). Codes that are not in any group
go to the default role, `ap_clerk`.

| Priority | Code | Trigger (source) | Approver role |
|---|---|---|---|
| 1 | `DUPLICATE_INVOICE` | Same vendor and normalised number, or same vendor + PO + total + date (`find_duplicates`) | `ap_duplicate_desk` |
| 2 | `VENDOR_UNKNOWN` | Vendor ID not in the vendor master (or not resolved) | `vendor_master_team` |
| 2 | `VENDOR_INACTIVE` | Vendor `active=False` | `vendor_master_team` |
| 2 | `VENDOR_MISMATCH` | Invoice vendor ≠ PO vendor | `vendor_master_team` |
| 3 | `PRICE_VARIANCE` | Billed price > PO price + allowance | `purchasing_buyer` |
| 3 | `QTY_EXCEEDS_ORDERED` | Invoiced qty > ordered × (1 + qty tol) | `purchasing_buyer` |
| 3 | `QTY_EXCEEDS_RECEIVED` | Invoiced qty > received × (1 + qty tol), when GRNs exist | `purchasing_buyer` |
| 3 | `LINE_NOT_ON_PO` | SKU not on the PO (including a missing SKU) | `purchasing_buyer` |
| 3 | `MISSING_GOODS_RECEIPT` | No GRN posted against the PO | `purchasing_buyer` |
| 3 | `PO_CLOSED` | PO status `closed` or `cancelled` | `purchasing_buyer` |
| 4 | `HIGH_VALUE` | `total >= HIGH_VALUE_THRESHOLD` | `ap_manager` |
| default | `MISSING_PO` | No PO reference, or PO not found | `ap_clerk` |
| default | `CURRENCY_MISMATCH` | Invoice currency ≠ PO currency | `ap_clerk` |
| default | `TOTAL_MISMATCH` | Lines ≠ subtotal, subtotal + tax ≠ total, or qty × price ≠ line amount | `ap_clerk` |
| default | `INVALID_LINE` | Line missing qty or price, or negative qty, price or amount | `ap_clerk` |
| default | `EXTRACTION_INCOMPLETE` | A required field or line items are missing | `ap_clerk` |
| default | `LOW_CONFIDENCE` | Field confidence < threshold | `ap_clerk` |
| default | `AGENT_NO_DECISION` | The agent never called `route_to_approver` successfully | policy role, else `ap_clerk` |

**Reason text.** For human review the reason is `"Needs human review: "` followed by every issue
message joined with spaces. Codes are de-duplicated while keeping their order. For auto-approval
the reason is `"3-way match passed within tolerances; no exceptions; below high-value threshold."`

Real examples captured from the running API:

```text
Needs human review: SKU-0306: billed unit price 82.67 exceeds PO price 72.17 by 14.5% (tolerance 2.00% / 0.50 abs).
Needs human review: SKU-1500: invoiced quantity 18 exceeds quantity received 4 (short shipment).
Needs human review: Possible duplicate of previously received invoice(s) inv_c046257b018f from vendor V1004.
Needs human review: Invoice total 25000 USD is at or above the high-value approval threshold 25000.
```

### 4.6 Duplicate detection

`normalize_invoice_number` (`engine.py:56`) works in four steps:

1. Upper-case the number.
2. Strip every character that is not A-Z or 0-9.
3. Strip a leading `INVOICE`, `INV`, `IN` or `BILL`.
4. Strip leading zeros (an empty result becomes `"0"`).

Verified examples:

| Raw | Normalised |
|---|---|
| `INV-001234`, `inv001234`, `INV 1234`, `1234` | `1234` |
| `BILL-77` | `77` |
| `A-77` | `A77` |
| `INVOICE-0099` | `99` |
| `000` | `0` |
| `None` | `""` |
| `INDIA-5` | `DIA5` (quirk: the `IN` prefix is stripped from real alphanumeric numbers) |

`find_duplicates` returns nothing when the invoice has no `vendor_id`. Otherwise, for each posted
invoice of the **same vendor**, except the invoice itself (`exclude_ref`), it is a hit if:

* **same number:** the normalised numbers are equal and non-empty, **or**
* **same content:** total, PO number and invoice date are all present and equal.

The ledger (`PostedInvoice`) is filled by `_register` after every routed invoice. A rejected
invoice is removed by `unregister_invoice`, but only when the ERP client has that method
(`InMemoryERP` does; `HttpERPClient` does not). This means a corrected re-submission is not flagged
as a duplicate in memory mode.

Verified live: submitting the same structured invoice under a new number (`T-1`) but with the same
vendor, PO, total and date was flagged as a duplicate of both earlier submissions.

### 4.7 High-value rule

The rule is in `decide_route` (`routing.py:96`), not in the match engine:
`total >= HIGH_VALUE_THRESHOLD` adds `HIGH_VALUE`. The comparison uses the raw amount in whatever
currency the invoice is in. It is added even when the match is clean, so a perfect 3-way match of
25,000 or more always goes to a person.

### 4.8 Policy guardrails (summary)

| Guardrail | Where |
|---|---|
| The agent may escalate, never relax: an agent `auto_approve` against a policy `human_review` is overridden; `decided_by` becomes `<agent>+policy_override` and the reason gets "(Agent proposed auto-approval; overridden by policy guardrail.)" | `enforce_policy`, `routing.py:125` |
| `route_to_approver(auto_approve)` is refused until `run_three_way_match` has run | `tools.py:276` |
| `route_to_approver` records only once; a second call returns an error | `tools.py:274` |
| Tool arguments are strictly validated (unknown tool, bad JSON, non-object, missing or extra field, wrong type, bad enum, reason under 10 chars) | `ToolExecutor.execute`, `tools.py:164` |
| No agent decision → `AGENT_NO_DECISION`, human review | `pipeline.py:104` |
| Agent crash → audit `agent_error`, then the fallback above | `pipeline.py:95` |
| Approve/reject only from `pending_review`, under a lock | `pipeline.py:147-182` |

---

## 5. The agent

### 5.1 Agent selection (`build_agent`, `agent/__init__.py:15`)

| `AGENT_MODE` | Azure OpenAI configured? | Result |
|---|---|---|
| `auto` (default) | yes (`AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`) | `LLMAgent` (`azure-openai-agent`) |
| `auto` | no | `PolicyAgent` (`policy-agent`) |
| `llm` | yes | `LLMAgent` |
| `llm` | no | `RuntimeError: AGENT_MODE=llm but AZURE_OPENAI_ENDPOINT/AZURE_OPENAI_API_KEY are not set` (verified at startup) |
| `policy` | any | `PolicyAgent` |

The extractor follows the same pattern (`build_extractor`). `EXTRACTOR_MODE=azure` without keys
raises `ExtractionError: EXTRACTOR_MODE=azure but AZURE_DI_ENDPOINT/KEY are not set` (verified).

### 5.2 Tools (`ToolExecutor`, `tools.py:105`)

Every schema is generated from the pydantic model. `title` is removed, `additionalProperties: false`
is set, and the tool is wrapped as `{"type":"function","function":{name, description, parameters}}`.

| Tool | Args schema | Returns |
|---|---|---|
| `get_vendor` | `vendor_id: str` (1 to 64), required | `{"found": true, "vendor": {...}}` or `{"found": false}` |
| `search_vendor_by_name` | `name: str` (2 to 200), required | Same shape. Matching is exact after normalisation (lower-case; commas and dots become spaces; whitespace collapsed) |
| `get_purchase_order` | `po_number: str` (1 to 64), required | `{"found": true, "purchase_order": {...}}` or `{"found": false}` |
| `get_goods_receipt` | `po_number: str` (1 to 64), required | `{"count": n, "goods_receipts": [...]}` |
| `check_duplicate_invoice` | none (`{}`) | `{"is_duplicate": bool, "matches": [invoice_ref, ...]}` |
| `run_three_way_match` | none | `{"matched": bool, "issues": [{"code","message"}], "policy_recommendation": {"route","reason","approver_role"}}`. Also stores `match_result` |
| `route_to_approver` | `decision: "auto_approve" \| "human_review"` (required), `reason: str` (10 to 2000, required), `approver_role: str \| null` (max 64) | `{"recorded": true, "decision": ...}`, or `{"error": ...}` if already decided or auto-approving before the match |

Tool errors are returned as dicts, never raised:

* `{"error": "Unknown tool '<name>'. Available: [...]"}`
* `{"error": "Arguments are not valid JSON: <msg>"}`
* `{"error": "Arguments must be a JSON object."}`
* `{"error": "Invalid arguments", "details": [{"field", "error"}]}`
* `{"error": "ERP unavailable: ..."}`

Every call (including failed ones) is recorded as `ToolCallRecord(name, arguments, ok,
result_summary)`. The summary is JSON truncated to 300 characters.

On a human-review decision recorded after the match, the codes are taken from
`match_result.issues`. The approver role is whatever the agent passed.

### 5.3 The policy agent (`policy_agent.py`)

This is a deterministic, fixed procedure:

1. `get_vendor` if there is a `vendor_id`, else `search_vendor_by_name` if there is a
   `vendor_name`.
2. `get_purchase_order` and `get_goods_receipt` if there is a `po_number`.
3. `check_duplicate_invoice`.
4. `run_three_way_match`.
5. `route_to_approver` with the policy's own route, its reason (truncated to 2000 characters), and
   the approver role (only for human review).

The result is 6 tool calls when a PO is present, 4 when not. In the n=400 run: 392 invoices with 6
calls and 8 with 4, an average of 5.96.

### 5.4 The LLM agent loop (`LLMAgent.run`, `llm_agent.py:81`)

* **Client.** `AzureOpenAI(azure_endpoint, api_key, api_version, max_retries=2)`.
* **Request.** `chat.completions.create(model=<deployment>, messages, tools=executor.schemas(),
  tool_choice="auto", temperature=AGENT_TEMPERATURE)`.
* **Initial messages.** The system prompt, plus a user message containing JSON with
  `invoice_ref`, `extracted_invoice`, `field_confidence` and `extraction_warnings`.
* **Loop.** `for i in 1..max_iterations` (`AGENT_MAX_ITERATIONS`, default 8):
  1. Call the API. **Any exception** is logged as `llm_call_failed` and **breaks** the loop.
  2. Append the assistant message, including its `tool_calls`.
  3. **No tool calls:** if a decision is recorded, or the model has already been nudged, break.
     Otherwise append the **nudge** as a user message once and continue.
  4. Execute up to `max_tool_calls_per_turn` (8) calls, each answered with a `role: tool` message
     (`tool_call_id`, JSON result). Extra calls in that turn get
     `{"error": "Too many tool calls in one turn."}`.
  5. If a decision is recorded, break.
* If the loop finishes without a `break`, it logs `agent_max_iterations`.
* **Failure → `AGENT_NO_DECISION`.** In every failure path (API error, nudge ignored, iteration
  limit) `executor.proposed_decision` is still `None`. The pipeline then builds the fallback
  human-review decision. Verified with a client that always raises: `pending_review`, codes
  `[AGENT_NO_DECISION]`, role `ap_clerk`, reason "Agent did not reach a routing decision. 3-way
  match passed within tolerances; ..."

### 5.5 Prompts (verbatim from `llm_agent.py`)

```text
SYSTEM_PROMPT:
You are an accounts-payable agent for a mid-size distributor.
For the invoice provided, use the tools to:
1. validate the vendor against the vendor master,
2. fetch the purchase order and goods receipts,
3. check for duplicate invoices,
4. call run_three_way_match (mandatory before any approval),
5. call route_to_approver exactly once.
Rules:
- Auto-approve only when run_three_way_match reports no issues and the policy recommendation
  is auto_approve.
- Otherwise route to human_review with a concise reason an AP clerk can act on: name the
  exception(s), the affected SKU(s), and the numbers involved.
- Never invent data that the tools did not return. If a tool returns an error, fix the
  arguments or escalate to human_review.

NUDGE:
You have not recorded a decision yet. Call run_three_way_match if you have not, then call route_to_approver.
```

### 5.6 `enforce_policy(proposed, policy)` (`routing.py:125`)

| Policy | Agent proposed | Final |
|---|---|---|
| `human_review` | `auto_approve` | The **policy** decision, with `decided_by="<agent>+policy_override"` and the reason suffixed "(Agent proposed auto-approval; overridden by policy guardrail.)" |
| any | `human_review` | The **agent's** decision (its reason is kept). `exception_codes` = policy codes + agent codes, de-duplicated. `approver_role` = agent role, else policy role, else `approver_for(codes)` |
| `auto_approve` | `auto_approve` | The agent's decision, unchanged |

**Consequence:** an LLM can only increase the review rate. It cannot lower recall relative to the
policy.

### 5.7 LLM agent vs policy agent

| Aspect | `PolicyAgent` | `LLMAgent` |
|---|---|---|
| Needs keys | No | Azure OpenAI endpoint and key |
| Determinism | Fully deterministic | Depends on the model; `AGENT_TEMPERATURE` defaults to 0 |
| Tool order | Fixed | Chosen by the model (the prompt suggests an order) |
| Reason text | Policy reason | Written by the model when it escalates. Policy reason on override |
| Final authority | Policy (identical) | Policy, through `enforce_policy` |
| Evaluated in `reports/` | Yes | **No**. Only tested with scripted fake clients |

---

## 6. Setup

### 6.1 Prerequisites

* Python **3.11 or 3.12** (`requires-python = ">=3.11"`; CI tests both). This review used 3.12.14.
* Optional: [uv](https://github.com/astral-sh/uv). `make venv` uses it when it is found.
* Optional: Docker (for `make docker-build` / `docker-run`). Docker was not available on the review
  machine, so the image build was **not** run here. CI builds it.
* Optional: an Azure subscription for Azure OpenAI and/or Document Intelligence.

Runtime dependencies (`pyproject.toml`): `fastapi>=0.110`, `uvicorn>=0.29`, `pydantic>=2.6`,
`pydantic-settings>=2.2`, `httpx>=0.27`, `openai>=1.30`, `azure-ai-documentintelligence>=1.0.0`.
Dev dependencies: `pytest>=8.0`, `ruff>=0.5`.

### 6.2 Install

```bash
make install            # make venv (uv venv --python 3.12, else python3 -m venv), then editable install of .[dev]
cp .env.example .env    # optional; leave the Azure values blank to run offline
make test
make lint
```

Without make:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
# or
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

Installing also creates two console scripts in `.venv/bin`: `invoice-agent-generate` and
`invoice-agent-eval`.

### 6.3 Environment variables (every field of `Settings`)

`Settings` reads environment variables (case-insensitive) and a `.env` file in the **current
working directory**. Unknown keys are ignored (`extra="ignore"`).

| Variable | Default | Allowed / type | Purpose |
|---|---|---|---|
| `EXTRACTOR_MODE` | `auto` | `auto`, `azure`, `offline` | Which extractor to use |
| `AGENT_MODE` | `auto` | `auto`, `llm`, `policy` | Which agent to use |
| `ERP_MODE` | `memory` | `memory`, `http` | Pipeline ERP client: the in-process `InMemoryERP` or `HttpERPClient` |
| `ERP_BASE_URL` | `http://localhost:8000/erp` | URL | Base URL for `HttpERPClient` |
| `SEED_DEMO_DATA` | `true` | bool | Load the synthetic ERP (vendors, POs, GRNs from `generate_dataset(400, DEMO_SEED)`) at startup |
| `DEMO_SEED` | `7` | int | Seed for the demo ERP |
| `AZURE_OPENAI_ENDPOINT` | unset | URL | Azure OpenAI resource endpoint |
| `AZURE_OPENAI_API_KEY` | unset | secret | Azure OpenAI key (`SecretStr`) |
| `AZURE_OPENAI_DEPLOYMENT` | `gpt-4o` | string | **Deployment name** passed as `model` |
| `AZURE_OPENAI_API_VERSION` | `2024-10-21` | string | API version |
| `AGENT_MAX_ITERATIONS` | `8` | int, 1 to 50 | LLM loop limit. Out of range fails validation at startup (verified with 99) |
| `AGENT_TEMPERATURE` | `0.0` | float | LLM temperature |
| `AZURE_DI_ENDPOINT` | unset | URL | Document Intelligence endpoint |
| `AZURE_DI_KEY` | unset | secret | Document Intelligence key (`SecretStr`) |
| `AZURE_DI_MODEL_ID` | `prebuilt-invoice` | string | DI model id. The mapping assumes `prebuilt-invoice` field names |
| `PRICE_TOLERANCE_PCT` | `0.02` | Decimal | Section 4.4 |
| `PRICE_TOLERANCE_ABS` | `0.50` | Decimal | Section 4.4 |
| `QTY_TOLERANCE_PCT` | `0.00` | Decimal | Section 4.4 |
| `TOTAL_TOLERANCE_ABS` | `1.00` | Decimal | Section 4.4 |
| `HIGH_VALUE_THRESHOLD` | `25000` | Decimal | Section 4.7 |
| `MIN_EXTRACTION_CONFIDENCE` | `0.70` | float, 0 to 1 | Section 4.2 |
| `LOG_LEVEL` | `INFO` | string | Root log level |
| `LOG_JSON` | `true` | bool | JSON logs (`true`) or plain text (`false`). With plain text, the `extra` fields (request_id and so on) are not printed |

"Configured" means **both** the endpoint and the key are non-empty (`azure_openai_configured`,
`azure_di_configured`). `.env.example` lists all of these variables.

### 6.4 Modes

| Goal | Settings |
|---|---|
| Fully offline (default with no keys) | Leave the Azure variables blank, or set `EXTRACTOR_MODE=offline AGENT_MODE=policy` |
| LLM agent, offline extraction | Azure OpenAI variables set, `EXTRACTOR_MODE=offline` |
| Full Azure | Both sets of Azure variables, modes `auto` (or `azure` / `llm` to fail fast when keys are missing) |
| Pipeline uses the ERP over HTTP | `ERP_MODE=http`, `ERP_BASE_URL=http://<host>:<port>/erp`. Verified against the service's own `/erp` router on port 8766. The URL must point at the port you actually run on |

`/health` reports the active `extractor`, `agent` and `erp_mode`.

> **Extractor mode is global.** When DI is configured (or `EXTRACTOR_MODE=azure`), **every**
> document goes to Azure DI. That includes `text/plain` uploads and the structured `invoice` JSON
> from `POST /invoices`. There is no per-content-type fallback to the offline extractor. Use
> `EXTRACTOR_MODE=offline` if you submit pre-extracted JSON.

### 6.5 Provisioning Azure step by step

The commands below are standard Azure CLI usage. They are not scripted in this repository. Check
model and region availability in your subscription, and treat names in `<angle brackets>` as
placeholders.

**Azure OpenAI (for the LLM agent):**

```bash
az login
az group create -n <rg> -l <region>
az cognitiveservices account create -n <aoai-name> -g <rg> -l <region> \
  --kind OpenAI --sku S0 --custom-domain <aoai-name>
# Deploy a chat model that supports tool calling (the code default deployment name is gpt-4o)
az cognitiveservices account deployment create -n <aoai-name> -g <rg> \
  --deployment-name gpt-4o --model-name gpt-4o --model-version <version> \
  --model-format OpenAI --sku-name Standard --sku-capacity <capacity>
az cognitiveservices account show -n <aoai-name> -g <rg> --query properties.endpoint -o tsv
az cognitiveservices account keys list -n <aoai-name> -g <rg> --query key1 -o tsv
```

**Document Intelligence (for PDF/image extraction):**

```bash
az cognitiveservices account create -n <di-name> -g <rg> -l <region> \
  --kind FormRecognizer --sku S0 --custom-domain <di-name>
az cognitiveservices account show -n <di-name> -g <rg> --query properties.endpoint -o tsv
az cognitiveservices account keys list -n <di-name> -g <rg> --query key1 -o tsv
```

**Wire them in** (`.env`, which is ignored by git):

```dotenv
AZURE_OPENAI_ENDPOINT=https://<aoai-name>.openai.azure.com/
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_DEPLOYMENT=gpt-4o          # your deployment name, not the model name
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_DI_ENDPOINT=https://<di-name>.cognitiveservices.azure.com/
AZURE_DI_KEY=<key>
AZURE_DI_MODEL_ID=prebuilt-invoice
```

**Verify:**

```bash
make serve
curl localhost:8000/health
# expect "extractor":"azure-di","agent":"azure-openai-agent"
```

Factory selection with both sets of keys present was verified to return `azure-openai-agent` and
`azure-di`. No live Azure call was made in this review.

Only API-key authentication is implemented (`AzureKeyCredential`; `api_key=`). Managed identity or
Entra ID auth would need code changes.

---

## 7. Running: Make, CLI and API

### 7.1 Make targets (`Makefile`)

Variables: `PY ?= .venv/bin/python`, `PORT ?= 8000`.

| Target | Command it runs | Notes |
|---|---|---|
| `venv` | `uv venv --python 3.12 .venv` or `python3 -m venv .venv` | |
| `install` | `venv`, then `uv pip install --python $(PY) -e ".[dev]"` or `$(PY) -m pip install -e ".[dev]"` | |
| `lint` | `ruff check src tests`; `ruff format --check src tests` | Verified: "All checks passed!", "39 files already formatted" |
| `format` | `ruff format src tests`; `ruff check --fix src tests` | Modifies files |
| `test` | `$(PY) -m pytest` | Verified: **138 passed** in about 1.2 s |
| `data` | `-m invoice_agent.synthetic.generator --n 400 --seed 7 --out data/synthetic` | |
| `eval` | `-m invoice_agent.evaluation.run --n 400 --seed 7 --out reports` | Overwrites `reports/` |
| `serve` | `-m uvicorn --factory invoice_agent.api.app:app_factory --reload --port $(PORT)` | Dev server with reload, binds 127.0.0.1 |
| `docker-build` | `docker build -t invoice-to-pay-agent .` | |
| `docker-run` | `docker run --rm -p $(PORT):8000 --env-file .env.example invoice-to-pay-agent` | Uses `.env.example`, not `.env` |
| `clean` | `rm -rf .pytest_cache .ruff_cache data/synthetic **/__pycache__` | Deletes generated data |

### 7.2 CLI and module commands

```bash
# Synthetic data (also: invoice-agent-generate)
python -m invoice_agent.synthetic.generator --n 400 --seed 7 --out data/synthetic
# -> wrote 400 invoices to data/synthetic: {"clean": 207, "duplicate": 18, "price_variance": 37,
#    "inactive_vendor": 13, "currency_mismatch": 11, "missing_grn": 14, "short_shipment": 30,
#    "missing_po": 17, "high_value": 27, "within_tolerance": 19, "unknown_line": 7}

# Evaluation (also: invoice-agent-eval). Flags: --n (400) --seed (7) --out (reports) --agent {policy,llm} (policy)
python -m invoice_agent.evaluation.run --n 400 --seed 7 --out reports
python -m invoice_agent.evaluation.run --agent llm      # needs Azure OpenAI keys; not run in this review

# Server
python -m uvicorn --factory invoice_agent.api.app:app_factory --port 8000
```

The generator writes:

* `erp.json`: seed, vendors, POs, GRNs
* `invoices.jsonl`: 400 labeled invoices with document, layout, scenario, noise, expected codes
  and truth
* `documents/SYN-0001.txt` to `SYN-0020.txt`: the first 20 documents

The evaluation CLI builds `Settings(extractor_mode="offline", agent_mode=<flag>)` **without**
`_env_file=None`. That means a `.env` in the working directory **does** change tolerances during
`make eval`. (`evaluate()` called with no settings uses `_env_file=None`.)

### 7.3 API endpoints

Interactive docs are at `/docs` (Swagger) and `/redoc`. Both returned 200. The OpenAPI schema is at
`/openapi.json`.

| Method | Path | Body / params | Success | Errors |
|---|---|---|---|---|
| GET | `/health` | n/a | 200 `{status, version, extractor, agent, erp_mode}` | n/a |
| POST | `/invoices` | JSON: exactly one of `document_text` (≤1,000,000 chars) or `invoice` (Invoice JSON); optional `filename` (≤255) | 201 `InvoiceRecord` | 422 validation; 422 `{detail:{message, invoice_id}}` when the record failed |
| POST | `/invoices/upload` | Raw body; `content-type` header (default `application/octet-stream`; parameters after `;` are dropped); query `filename` (≤255) | 201 `InvoiceRecord` | 400 empty body; 413 over 10 MB; 422 failed record |
| GET | `/invoices` | query `status` (one of the 6 statuses, optional) | 200 list, sorted by `created_at` | 422 bad status |
| GET | `/invoices/{id}` | n/a | 200 `InvoiceRecord` | 404 |
| GET | `/invoices/{id}/audit` | n/a | 200 `list[AuditEvent]` | 404 |
| POST | `/invoices/{id}/approve` | `{approver (1 to 120), comment? (≤2000)}` | 200 `InvoiceRecord` | 404, 409, 422 |
| POST | `/invoices/{id}/reject` | `{approver (1 to 120), reason (3 to 2000)}` | 200 `InvoiceRecord` | 404, 409, 422 |
| GET | `/erp/vendors` | query `name` (optional; exact normalised match) | 200 list | n/a |
| GET | `/erp/vendors/{vendor_id}` | n/a | 200 `Vendor` | 404 `vendor X not found` |
| GET | `/erp/purchase-orders/{po_number}` | n/a | 200 `PurchaseOrder` | 404 `PO X not found` |
| GET | `/erp/goods-receipts` | query `po_number` (required) | 200 list | 422 when missing |
| GET | `/erp/posted-invoices` | query `vendor_id` (required) | 200 list | 422 when missing |
| POST | `/erp/posted-invoices` | `PostedInvoice` JSON | 201 `{status:"registered", invoice_ref}` | 422 |

Every response carries `x-request-id`. An incoming `x-request-id` is echoed back; otherwise a uuid4
hex is generated. An unhandled exception becomes 500 `{"detail":"Internal server error",
"request_id":...}`.

### 7.4 Captured curl session

These were run against `python -m uvicorn --factory invoice_agent.api.app:app_factory --port 8765`
with no `.env` and a clean environment (so offline mode, demo ERP seeded with seed 7). Invoice ids
are random per run.

**Health**

```bash
curl -si localhost:8765/health
```
```text
HTTP/1.1 200 OK
content-type: application/json
x-request-id: 37808e15dfdd41e296af8f7079d9535a

{"status":"ok","version":"0.1.0","extractor":"offline-heuristic","agent":"policy-agent","erp_mode":"memory"}
```

**Upload a price-variance invoice (layout B)**

```bash
curl -s -X POST "localhost:8765/invoices/upload?filename=pv.txt" \
  -H "content-type: text/plain" --data-binary @examples/price_variance_layout_b.txt
```

Response (201), abridged. The 5 extracted lines, 5 line matches and the full tool-call summaries are
trimmed:

```json
{
  "id": "inv_b32e36a2419c",
  "status": "pending_review",
  "source_filename": "pv.txt",
  "extraction": {
    "invoice": {"invoice_number": "BILL-85752", "vendor_id": "V1003",
                "vendor_name": "Silverline Logistics LLC", "po_number": "PO-450006",
                "invoice_date": "2026-05-02", "currency": "USD",
                "subtotal": "15484.30", "tax": "0.00", "total": "15484.30", "lines": ["...5 lines..."]},
    "field_confidence": {"invoice_number": 0.95, "vendor_id": 0.95, "vendor_name": 0.95,
                         "po_number": 0.95, "invoice_date": 0.95, "subtotal": 0.95, "tax": 0.95,
                         "total": 0.95, "currency": 0.95, "line_items": 0.95},
    "extractor": "offline-heuristic", "warnings": []
  },
  "match": {
    "matched": false,
    "issues": [{"code": "PRICE_VARIANCE",
                "message": "SKU-0306: billed unit price 82.67 exceeds PO price 72.17 by 14.5% (tolerance 2.00% / 0.50 abs).",
                "line_sku": "SKU-0306",
                "details": {"invoiced": "82.67", "po": "72.17", "pct": "14.5"}}],
    "lines": [{"sku": "SKU-0306", "invoiced_qty": "41", "ordered_qty": "41", "received_qty": "41",
               "invoiced_price": "82.67", "po_price": "72.17", "matched": false}, "...4 matched lines..."]
  },
  "decision": {
    "route": "human_review",
    "reason": "Needs human review: SKU-0306: billed unit price 82.67 exceeds PO price 72.17 by 14.5% (tolerance 2.00% / 0.50 abs).",
    "approver_role": "purchasing_buyer",
    "exception_codes": ["PRICE_VARIANCE"],
    "decided_by": "policy-agent"
  },
  "agent": "policy-agent",
  "tool_calls": [
    {"name": "get_vendor", "arguments": {"vendor_id": "V1003"}, "ok": true, "result_summary": "{\"found\": true, ...}"},
    {"name": "get_purchase_order", "arguments": {"po_number": "PO-450006"}, "ok": true, "result_summary": "..."},
    {"name": "get_goods_receipt", "arguments": {"po_number": "PO-450006"}, "ok": true, "result_summary": "..."},
    {"name": "check_duplicate_invoice", "arguments": {}, "ok": true, "result_summary": "{\"is_duplicate\": false, \"matches\": []}"},
    {"name": "run_three_way_match", "arguments": {}, "ok": true, "result_summary": "..."},
    {"name": "route_to_approver", "arguments": {"decision": "human_review", "reason": "...", "approver_role": "purchasing_buyer"},
     "ok": true, "result_summary": "{\"recorded\": true, \"decision\": \"human_review\"}"}
  ],
  "audit": [
    {"actor": "system", "action": "received", "detail": {"content_type": "text/plain", "bytes": 487}},
    {"actor": "offline-heuristic", "action": "extracted", "detail": {"min_confidence": 0.95, "warnings": []}},
    {"actor": "policy-agent", "action": "routed", "detail": {"route": "human_review", "reason": "...",
     "approver_role": "purchasing_buyer", "exception_codes": ["PRICE_VARIANCE"], "tool_calls": 6}}
  ],
  "error": null
}
```

**Clean invoices.** Layout C has no vendor ID and is resolved by name. Layout B then shows a
duplicate on re-upload:

```text
clean_layout_c.txt -> 201 status=auto_approved
  reason "3-way match passed within tolerances; no exceptions; below high-value threshold."
clean_layout_b.txt -> 201 status=auto_approved (id inv_c046257b018f)
clean_layout_b.txt again -> 201 status=pending_review, approver_role=ap_duplicate_desk,
  codes [DUPLICATE_INVOICE],
  reason "Needs human review: Possible duplicate of previously received invoice(s) inv_c046257b018f from vendor V1004."
short_shipment_layout_c.txt -> 201 status=pending_review, purchasing_buyer, [QTY_EXCEEDS_RECEIVED],
  reason "Needs human review: SKU-1500: invoiced quantity 18 exceeds quantity received 4 (short shipment)."
```

**Audit trail of the layout C invoice** (shows vendor resolution):

```bash
curl -s localhost:8765/invoices/<id>/audit
```
```json
[
  {"at": "2026-12-03T12:17:58.303808Z", "actor": "system", "action": "received", "detail": {"content_type": "text/plain", "bytes": 492}},
  {"at": "2026-12-03T12:17:58.304577Z", "actor": "offline-heuristic", "action": "extracted", "detail": {"min_confidence": 0.95, "warnings": []}},
  {"at": "2026-12-03T12:17:58.304609Z", "actor": "system", "action": "vendor_resolved_by_name", "detail": {"vendor_id": "V1028"}},
  {"at": "2026-12-03T12:17:58.304997Z", "actor": "policy-agent", "action": "routed", "detail": {"route": "auto_approve",
   "reason": "3-way match passed within tolerances; no exceptions; below high-value threshold.", "approver_role": null, "exception_codes": [], "tool_calls": 6}}
]
```

**Structured JSON submission.** This example has a new invoice number but the same vendor, PO,
total and date as SYN-0001, so it is caught as a content duplicate:

```bash
curl -s -X POST localhost:8765/invoices -H "content-type: application/json" -d '{
  "filename":"structured.json",
  "invoice":{"invoice_number":"T-1","vendor_id":"V1004","po_number":"PO-450001",
    "invoice_date":"2026-04-15","currency":"CAD","subtotal":"3529.92","tax":"176.50","total":"3706.42",
    "lines":[{"sku":"SKU-0402","quantity":"14","unit_price":"34.29","amount":"480.06"},
             {"sku":"SKU-0400","quantity":"33","unit_price":"92.42","amount":"3049.86"}]}}'
```
```text
201 pending_review, ap_duplicate_desk, [DUPLICATE_INVOICE]
reason: "Needs human review: Possible duplicate of previously received invoice(s) inv_c046257b018f, inv_fcdb8c94e5d2 from vendor V1004."
field_confidence: every present field = 1.0
```

`document_text` submission: `{"document_text": "<contents of examples/clean_layout_c.txt>",
"filename": "a.txt"}` returned 201. It went to `pending_review` / `DUPLICATE_INVOICE` here only
because the same document had been uploaded earlier in the session.

**Review queue, approve, reject**

```bash
curl "localhost:8765/invoices?status=pending_review"
curl -X POST localhost:8765/invoices/inv_b32e36a2419c/approve \
     -H "content-type: application/json" -d '{"approver":"jane.doe","comment":"Price increase agreed"}'
# 200 status=approved; last audit {"actor":"jane.doe","action":"approved","detail":{"comment":"Price increase agreed"}}
curl -X POST localhost:8765/invoices/inv_fcdb8c94e5d2/reject \
     -H "content-type: application/json" -d '{"approver":"jane.doe","reason":"Vendor to re-issue"}'
# 200 status=rejected; last audit {"actor":"jane.doe","action":"rejected","detail":{"reason":"Vendor to re-issue"}}
```

After the reject, `GET /erp/posted-invoices?vendor_id=V1004` no longer listed `inv_fcdb8c94e5d2`
(it was unregistered).

**Error responses (all captured)**

| Request | Status | Body |
|---|---|---|
| Approve the already-approved invoice | 409 | `{"detail":"Invoice inv_b32e36a2419c is 'approved'; only pending_review invoices can be approved or rejected."}` |
| Approve an `auto_approved` invoice | 409 | `{"detail":"Invoice inv_c046257b018f is 'auto_approved'; only pending_review invoices can be approved or rejected."}` |
| `GET /invoices/inv_nope` (and `/audit`) | 404 | `{"detail":"Invoice inv_nope not found"}` |
| Reject with `reason:"no"` | 422 | `string_too_short`, `loc ["body","reason"]`, min_length 3 |
| `POST /invoices` with both or neither field | 422 | `"Value error, Provide exactly one of 'document_text' or 'invoice'."` |
| Upload malformed JSON `{"total": "abc"` | 422 | `{"detail":{"message":"extraction failed: Invalid invoice JSON: Expecting ',' delimiter: line 1 column 16 (char 15)","invoice_id":"inv_1ef9b8c23efa"}}` |
| Upload binary as `application/pdf` (offline mode) | 422 | `{"detail":{"message":"extraction failed: Offline extractor only supports UTF-8 text or JSON documents; configure Azure Document Intelligence for PDFs/images.","invoice_id":"inv_86ea78460e2f"}}` |
| Empty upload body | 400 | `{"detail":"Empty request body"}` |
| Upload of 10 MB + 1 byte | 413 | `{"detail":"Document too large"}` |
| `GET /invoices?status=bogus` | 422 | enum error listing the 6 statuses |
| `GET /erp/goods-receipts` without `po_number` | 422 | `missing`, `loc ["query","po_number"]` |
| ERP unreachable (`ERP_MODE=http`, bad URL; via TestClient) | 422 | `{"detail":{"message":"ERP unavailable: ERP request failed: [Errno 61] Connection refused","invoice_id":"inv_..."}}` |

Failed records stay queryable: `GET /invoices?status=failed` returned both failed uploads with their
`error` messages.

**Mock ERP**

```bash
curl localhost:8765/erp/purchase-orders/PO-450009
# {"po_number":"PO-450009","vendor_id":"V1022","currency":"CAD","status":"open","lines":[
#   {"line_no":1,"sku":"SKU-2205","description":"Steel shelving bracket","quantity":"45","unit_price":"122.92"}, ...4 lines]}
curl "localhost:8765/erp/goods-receipts?po_number=PO-450009"
# [{"grn_number":"GRN-780009","po_number":"PO-450009","received_date":"2026-02-26","lines":[{"sku":"SKU-2205","quantity_received":"45"}, ...]}]
curl "localhost:8765/erp/vendors?name=meridian%20industrial%20supply"
# [{"vendor_id":"V1028","name":"Meridian Industrial Supply","currency":"USD","active":true}]
curl localhost:8765/erp/vendors/V9999
# 404 {"detail":"vendor V9999 not found"}
curl -X POST localhost:8765/erp/posted-invoices -H "content-type: application/json" \
     -d '{"invoice_ref":"ext-1","vendor_id":"V1001","invoice_number":"INV-77","total":"10.00"}'
# 201 {"status":"registered","invoice_ref":"ext-1"}
```

The demo ERP has 30 vendors. Two are inactive: `V1029` Cascade Chemicals Inc. (USD) and `V1030`
Orion Chemicals Inc. (EUR). There are 365 POs and 351 GRNs. The AP ledger starts **empty**:
`build_erp` does not pre-register the synthetic invoices.

### 7.5 Example documents (`examples/`)

Each file is byte-identical to a document in `data/synthetic/documents/` (verified with `cmp`), so
it matches the demo ERP seeded with `DEMO_SEED=7`.

| File | Same as | Layout | Outcome (fresh server) |
|---|---|---|---|
| `clean_layout_b.txt` | `SYN-0001` | B (`From:`, `Supplier ID:`, `x qty @ price = amount` rows, `Amount Due (CAD)`) | `auto_approved` |
| `clean_layout_c.txt` | `SYN-0008` | C (no vendor ID, `Bill Number`, long date, `USD` on amounts) | `auto_approved`, vendor `V1028` resolved by name |
| `price_variance_layout_b.txt` | `SYN-0009` | B | `pending_review`, `PRICE_VARIANCE`, `purchasing_buyer` |
| `short_shipment_layout_c.txt` | `SYN-0017` | C | `pending_review`, `QTY_EXCEEDS_RECEIVED`, `purchasing_buyer` |

Re-uploading any of them in the same server process gives `DUPLICATE_INVOICE`. Restart the server
(the ledger is in memory) or reject the earlier copy to reset.

---

## 8. Synthetic data and evaluation methodology

### 8.1 Generator parameters (`synthetic/generator.py`)

| Parameter | Value |
|---|---|
| Vendors | 30 (`V1001` to `V1030`). The last 2 are inactive. Currency: USD if `r<0.8`, EUR if `r<0.9`, else CAD. For seed 7: 22 USD, 6 CAD, 2 EUR |
| Vendor catalog | 8 SKUs each, `SKU-{(i+1)*100+j:04d}`, prices uniform 2 to 150 |
| Vendor tax rate | one of 0, 0.05, 0.0625, 0.08 |
| Invoice number prefix | one of `INV-`, `""`, `BILL-`, `INV`, followed by a 5-digit running number |
| Lines per invoice | 1 to 5. Quantity 1 to 60 (high value: 20 to 60, price × 8 to 20) |
| PO / GRN numbering | `PO-450001...`, `GRN-780001...` |
| Invoice dates | 2026-01-05 + 0 to 170 days. GRN received 0 to 6 days before |
| Non-high-value cap | Quantities are halved until total < 80% of 25,000 |
| High value | Quantities are doubled until total ≥ 25,000 |
| Layout weights | A 0.5, B 0.3, C 0.2 (seed 7: A 209, B 117, C 74) |
| OCR noise | `OCR_NOISE_RATE = 0.12`. Of the noisy documents, `OCR_UNRECOVERABLE_SHARE = 0.30`. Seed 7: none 342, recoverable 44, unrecoverable 14. Duplicates never get noise (they `continue` before the noise step) |
| Recoverable noise | 1 to 3 swaps of `0→O`, `1→l`, `5→S` in totals, PO lines or the numeric tail of item rows |
| Unrecoverable noise | One of `drop_po` (remove the PO line), `transpose_total` (swap two adjacent differing digits of the total), `drop_row` (remove one item row if there are more than 1). Can be a no-op: 2 of the 14 "unrecoverable" seed-7 documents (SYN-0011, SYN-0056) were unchanged |
| Bill-to | Layout B prints `Bill To: Northwind Distribution Inc.` |

### 8.2 Injected scenarios and their mix

| Scenario | Weight | Expected codes | Injection | Seed 7 count |
|---|---|---|---|---|
| `clean` | 0.54 | none | n/a | 207 |
| `within_tolerance` | 0.06 | none | One line priced +0.2% to 1.5% | 19 |
| `price_variance` | 0.08 | `PRICE_VARIANCE` | One line priced +5% to 20%, and at least +0.75 | 37 |
| `short_shipment` | 0.07 | `QTY_EXCEEDS_RECEIVED` | GRN quantity reduced on one line | 30 |
| `missing_po` | 0.04 | `MISSING_PO` | PO number removed or random unknown `PO-1xxxxx`. No PO created | 17 |
| `duplicate` | 0.05 | `DUPLICATE_INVOICE` (+ the original's codes) | Copy of one of the last 60 invoices, number as-is, digits only, `INV-digits` or `INV digits`, possibly a different layout | 18 |
| `currency_mismatch` | 0.03 | `CURRENCY_MISMATCH` | Invoice currency differs from the vendor/PO currency | 11 |
| `inactive_vendor` | 0.02 | `VENDOR_INACTIVE` | One of the 2 inactive vendors | 13 |
| `high_value` | 0.06 | `HIGH_VALUE` | Total ≥ 25,000 | 27 |
| `missing_grn` | 0.03 | `MISSING_GOODS_RECEIPT` | No GRN | 14 |
| `unknown_line` | 0.02 | `LINE_NOT_ON_PO` | An extra catalog SKU that is not on the PO | 7 |

Labels: `expected_needs_review = bool(expected_codes)`. For seed 7, **174 of 400** need review, so
the **maximum achievable touchless rate is 226/400 = 56.5%**. By weights, about 60% of invoices are
designed to be touchless (clean + within_tolerance).

### 8.3 Metric definitions

* **Field accuracy.** For each of 9 fields, exact equality with the truth after `strip()` on
  strings. `line_items` compares the sorted `(sku, qty, unit_price)` tuples. A failed extraction
  counts as wrong on every field.
* **Caveat.** The pipeline's `extraction` object is mutated by `_enrich`. So for layout C (no
  vendor ID printed), `vendor_id` accuracy counts the **ERP name lookup**, not extraction.
* **Touchless rate.** Count of `auto_approved` / n. Every other status counts as review.
* **Routing metrics.** Confusion matrix with positive = needs review. Precision, recall and F1 are
  rounded to 4 dp.
* **False auto-approvals.** Expected review, predicted auto.
* **Auto-approved with wrong total.** Predicted auto, and the extracted total ≠ truth.
* **Exception-code recall.** Per expected code, whether it appears in `decision.exception_codes`.
* **Per scenario.** n and the share routed to review.
* **Cycle time.** Sampled per invoice with `random.Random(seed * 100_003 + idx)` (common random
  numbers across systems). Summarised as mean, median and p90 (`sorted[int(0.9*(n-1))]`).

### 8.4 RPA baseline logic (`evaluation/baseline.py`)

* **Extraction.** Layout A exact labels only (`Invoice No:`, `Vendor ID:`, `PO Number:`,
  `Invoice Date: YYYY-MM-DD`, `Currency:`, `Subtotal:`, `Tax:`, `Total Due:`), rows matching
  `SKU-\d+ | ... |`. No OCR correction. So it reads roughly the 52% of documents that are layout A.
* **Decision** (`"RPA rule failed"` with no reason, for any failure):
  1. Any of invoice_number, vendor_id, po_number, currency or total missing, no lines, or a line
     without qty or price.
  2. Exact-string duplicate (`invoice_number ==`). It registers every invoice it gets this far,
     **before** the remaining checks.
  3. Vendor unknown or inactive, PO missing, or PO vendor ≠ invoice vendor.
  4. Currency ≠ PO currency.
  5. No GRNs.
  6. For each line: SKU not on the PO, unit price ≠ PO price (exact), or qty ≠ received qty
     (exact).
  7. Total ≥ high-value threshold.
* Otherwise `"RPA rules passed"` (auto-approve).
* Cycle time uses the `review_unexplained` distribution for its reviews.

### 8.5 Cycle-time model (`CycleTimeModel`), assumptions only

| Path | Distribution (business days) |
|---|---|
| Touchless | Uniform(0.05, 0.5) |
| Review with a stated reason | Exp(mean 1.0) + 0.10 |
| Review without a reason (RPA) | Exp(mean 1.5) + 0.25 |
| Manual status quo | Exp(mean 5.0) |

These parameters are **chosen**, not fitted to any data. The "5-day" manual figure is an input
(mean 5.0), so the manual result of 5.04 days restates that assumption. It is not a finding.

### 8.6 Actual results (`reports/eval_results.json`, n=400, seed=7)

Extractor `offline-heuristic`, agent `policy-agent`. Config: price tolerance 0.02 / 0.50, qty
0.00, high value 25000, min confidence 0.7.

| Metric | Agentic | RPA |
|---|---|---|
| Field accuracy overall | 0.9967 | 0.5147 |
| Touchless | 0.55 (220) | 0.2675 (107) |
| TP / FP / FN / TN | 174 / 6 / 0 / 220 | 169 / 124 / 5 / 102 |
| Precision / recall / F1 | 0.9667 / 1.0 / 0.9831 | 0.5768 / 0.9713 / 0.7238 |
| False auto-approvals | 0 | 5 (SYN-0003, -0049, -0244, -0365, -0367; reformatted duplicates) |
| Auto-approved with wrong total | 0 | 3 (SYN-0002, -0165, -0220) |
| Cycle time mean / median / p90 | 0.64 / 0.37 / 1.6 | 1.42 / 0.89 / 3.27 |
| Manual status quo mean / median / p90 | 5.04 / 3.6 / 11.0 | n/a |
| Avg tool calls per invoice | 5.96 | n/a |

**Per-field accuracy (agentic):** all fields 100% except `po_number` 99.2%, `total` 99.0% and
`line_items` 98.8%. **By layout:** A 99.6%, B 99.8%, C 99.7%. **By noise:** none 100%,
recoverable 100%, unrecoverable 90.5%.

**Exception-code recall:** 100% for every code except `PRICE_VARIANCE` 97.4% and
`QTY_EXCEEDS_RECEIVED` 93.3%. All three misses are documents with unrecoverable noise, and all
three still went to review under another code:

* SYN-0089: PO line dropped → `MISSING_PO`
* SYN-0194: PO line dropped → `MISSING_PO`
* SYN-0348: item row dropped → `TOTAL_MISMATCH`

**The 6 false positives (agentic)** are all clean invoices with unrecoverable noise (verified by
re-rendering each truth and diffing):

| Id | Damage | Code raised |
|---|---|---|
| SYN-0002 | total transposed 893.97 → 983.97 | `TOTAL_MISMATCH` |
| SYN-0165 | total transposed 5451.88 → 4551.88 | `TOTAL_MISMATCH` |
| SYN-0220 | total transposed 11355.47 → 13155.47 | `TOTAL_MISMATCH` |
| SYN-0092 | item row dropped | `TOTAL_MISMATCH` |
| SYN-0221 | item row dropped | `TOTAL_MISMATCH` |
| SYN-0151 | PO line dropped | `MISSING_PO` |

**Approver mix (agentic, n=400, computed in this review):** auto 220, `purchasing_buyer` 85,
`ap_clerk` 37, `ap_manager` 27, `ap_duplicate_desk` 18, `vendor_master_team` 13.

**Seed sensitivity (computed in this review, n=400, offline/policy):**

| Seed | Needs review | Touchless | Field acc. | Precision | Recall | False auto | Mean CT | RPA touchless |
|---|---|---|---|---|---|---|---|---|
| 1 | 151 | 59.25% | 99.58% | 92.64% | 100% | 0 | 0.61 | 26.5% |
| 2 | 155 | 59.5% | 99.72% | 95.68% | 100% | 0 | 0.58 | 26.75% |
| 3 | 160 | 58.0% | 99.67% | 95.24% | 100% | 0 | 0.63 | 28.0% |
| 7 | 174 | 55.0% | 99.67% | 96.67% | 100% | 0 | 0.64 | 26.75% |
| 42 | 174 | 54.75% | 99.75% | 96.13% | 100% | 0 | 0.62 | 27.25% |

The CI smoke run (`--n 120 --seed 7`) gives touchless 54.17%, field accuracy 99.72%, precision
96.36%, recall 100%.

### 8.7 Caveats (read before quoting any number)

1. **Synthetic data.** The extractor and the generator were written by the same author.
   Near-perfect field accuracy on clean and recoverably noisy text is expected and says nothing
   about Azure DI on real scans.
2. **The touchless rate is capped by the label mix** (56.5% for seed 7). It measures "did we
   avoid needless escalations", not real-world straight-through processing.
3. **Recall of 100% is by construction close to guaranteed.** The labels are generated from the
   same rules the engine checks. The interesting number is false positives.
4. **The LLM agent is not evaluated.** Only scripted fake clients are tested.
5. **Cycle time is simulated** from assumed distributions. The manual baseline restates its input.
6. **The RPA baseline is a strawman by design.** It reads one template, uses zero tolerance and
   matches duplicates on exact strings. A tuned commercial RPA would do better.
7. **`vendor_id` accuracy for layout C** includes the ERP lookup by name (Section 8.3).

---

## 9. Testing and QA

### 9.1 How to run

```bash
make test                         # or: .venv/bin/python -m pytest   (pyproject adds -q, testpaths=tests, pythonpath=src)
.venv/bin/python -m pytest -o addopts="" -p no:cacheprovider   # verbose summary: "138 passed in 1.16s"
make lint
```

### 9.2 Test inventory (138 tests, verified with `--collect-only`)

| File | Tests | Covers |
|---|---|---|
| `tests/conftest.py` | fixtures | Offline/policy `settings`; `make_vendor/po/grn/invoice/extraction`; `erp` (V1 active, V2 inactive, V3; PO-1 with a GRN, PO-2 for V3 without one); `processor`; `LAYOUT_A` text |
| `test_matching.py` | 32 | Clean match; price variance beyond and within the pct and abs tolerances; under-billing allowed; configurable tolerances; short shipment; qty tolerance; qty exceeds ordered; multiple receipts summed; missing PO ref vs PO not found; missing GRN; unknown/inactive vendor; vendor mismatch; currency mismatch; closed PO; line not on PO; total mismatch and rounding; all issues reported; `normalize_invoice_number` (8 cases); duplicates by number and by content; not a duplicate for another vendor or for itself |
| `test_extraction.py` | 21 | Layouts A, B, C; OCR correction lowers confidence and adds warnings; JSON documents; invalid JSON and binary raise; empty text; `parse_amount` (5 cases); `parse_date` (6 formats including OCR) and garbage; Azure DI mapping with a fake document; `build_extractor` selection |
| `test_routing.py` | 10 | Clean auto-approve; high value → `ap_manager` with reason; configurable threshold; reason and owner from a match issue; missing required fields; low confidence; approver priority; guardrail blocks auto-approval; agent may escalate; agreeing auto-approval passes |
| `test_agent.py` | 23 | OpenAI function schemas (`additionalProperties: false`, required fields, enum); tool lookups; 8 invalid-call cases return errors; no auto-approve before the match; route only once; ERP errors become tool errors; policy agent sequence; LLM with a scripted `FakeClient`: happy path, auto-approval overridden (`policy_override`), max-iteration guard (3 requests then `AGENT_NO_DECISION`, match still computed), recovery from invalid args, nudge then escalate, API failure → human review, escalation reason and role kept; `build_agent` selection; high value → manager |
| `test_pipeline.py` | 10 | Touchless with audit `[received, extracted, routed]`; exception with reason; resubmission → duplicate desk; approve/reject lifecycle; cannot approve touchless or unknown; rejected invoice can be resubmitted without a duplicate flag; extraction failure recorded; vendor resolved by name; agent crash does not lose the invoice; store status filter |
| `test_api.py` | 15 | Health; request-id propagation; submit text then get and audit; structured submit; submit validation; review approve/reject flow; reject; 409 on touchless; 404; raw upload; upload errors; mock ERP endpoints; `HttpERPClient` against the mock router; HTTP client errors (500, connect refused → `ERPError`); app boots with seeded data (30 vendors) |
| `test_synthetic_eval.py` | 7 | Generator is deterministic per seed; label consistency (all 11 scenarios, subtotal + tax = total, all 3 noise kinds); noise-free docs extract exactly (layout C excludes vendor_id); RPA reads only its template; routing metrics math; `summarize_cycle`; small end-to-end `evaluate` + `main` writes reports |
| `test_qa_regressions.py` | 20 | Regression tests for the QA findings (below) |

### 9.3 QA findings fixed (from `tests/test_qa_regressions.py`)

The repository has a single commit, so the before/after code cannot be shown from history. The
table maps each regression test group to the code that now handles it.

| # | Bug | Fix in code | Regression tests |
|---|---|---|---|
| 1 | Inflated line `amount` next to a correct unit price was auto-approved (the price check passed and the header totals agreed with the inflated amount) | `check_lines`: `|qty×price − amount| > max(TOTAL_TOLERANCE_ABS, qty×0.005)` → `TOTAL_MISMATCH` (`engine.py:180`) | `test_inflated_line_amount_with_correct_unit_price_is_flagged`, `test_line_amount_rounding_within_tolerance_passes` |
| 2 | A missing unit price or quantity skipped the checks | `INVALID_LINE` when qty is missing or both price and amount are missing; `_effective_unit_price` derives price = amount / qty | `test_missing_unit_price_uses_amount_over_qty_for_price_check`, `test_line_without_quantity_cannot_auto_approve` |
| 3 | Negative lines (could net down the quantity checked against receipts) | `INVALID_LINE` for any negative qty, price or amount | `test_negative_quantity_is_flagged`, `test_negative_line_cannot_net_down_quantity_of_duplicate_sku`, `test_negative_unit_price_is_flagged`, `test_invalid_line_routes_to_human_review` |
| 4 | Same SKU on several PO lines (the last line overwrote the earlier ones) | Ordered quantity summed; lowest PO price used | `test_po_with_duplicate_sku_lines_sums_ordered_quantity`, `test_po_with_duplicate_sku_lines_uses_lowest_price` |
| 5 | NaN / Infinity amounts poisoned comparisons | `parse_amount` rejects non-finite values | `test_parse_amount_rejects_non_finite` (4 cases), `test_nan_total_in_text_document_does_not_crash` |
| 6 | Deeply nested JSON caused a `RecursionError` crash (500) | `_from_json` catches `RecursionError` → `ExtractionError` → 422 with `invoice_id` | `test_deeply_nested_json_is_a_clean_extraction_error`, `test_offline_extractor_deep_json_raises_extraction_error` |
| 7 | ERP path ids were not URL-encoded (path traversal / wrong resource) | `quote(id, safe='')` in `HttpERPClient` | `test_http_erp_client_encodes_path_segments` (`PO-1/../../vendors/V1` → `PO-1%2F..%2F..%2Fvendors%2FV1`) |
| 8 | Zero-priced PO line crashed with division by zero | pct reported as 100.0 when the PO price is 0 | `test_price_variance_against_zero_priced_po_line_does_not_crash` |
| 9 | An unexpected extractor exception gave a 500 with no record | `process` catches `Exception` → `failed` record ("extraction failed unexpectedly: <Type>") | `test_unexpected_extractor_error_is_recorded_as_failed` |

The project brief counts these as 7 bugs. The test file splits the "NaN/recursion/zero-price
crashes" group into separate rows, and adds the extractor-crash case, which gives the 9 groups
above.

### 9.4 CI pipeline (`.github/workflows/ci.yml`)

* **Triggers:** push to `main`, and any pull request. Permissions: `contents: read`.
* **Job `test`** (ubuntu-latest, matrix Python 3.11 and 3.12, `fail-fast: false`):
  1. checkout
  2. setup-python with pip cache
  3. `pip install -e ".[dev]"`
  4. `ruff check` + `ruff format --check`
  5. `pytest`
  6. Offline evaluation smoke run `--n 120 --seed 7 --out /tmp/reports`
* **Job `docker`** (`needs: test`):
  1. `docker build -t invoice-to-pay-agent .`
  2. `docker run -d -p 8000:8000`
  3. Poll `curl -fs localhost:8000/health` up to 20 times, 1 s apart. On failure, print
     `docker logs` and exit 1.

---

## 10. Deployment and operations runbook

### 10.1 Docker

`Dockerfile`:

* Base `python:3.12-slim`, with `PYTHONDONTWRITEBYTECODE`, `PYTHONUNBUFFERED`, `PIP_NO_CACHE_DIR`
  and `PIP_DISABLE_PIP_VERSION_CHECK`.
* Copies `pyproject.toml`, `README.md` and `src/`, then `pip install .` (non-editable, no dev
  deps).
* Runs as non-root `appuser` (uid 10001). Exposes 8000.
* `HEALTHCHECK` every 30 s (timeout 3 s, start period 10 s, 3 retries) using Python `urllib` on
  `/health`.
* `CMD uvicorn --factory invoice_agent.api.app:app_factory --host 0.0.0.0 --port 8000` (single
  worker, no `--reload`).

`.dockerignore` excludes `.venv .git .github .pytest_cache .ruff_cache __pycache__ *.pyc .env
data/synthetic reports tests`.

```bash
make docker-build
make docker-run                    # uses --env-file .env.example (offline defaults)
# with real configuration:
docker run --rm -p 8000:8000 --env-file .env invoice-to-pay-agent
```

The Docker build was not executed in this review because Docker is not installed on the machine.
CI builds and probes it.

### 10.2 Logging and request ids

* Logs go to stdout, one JSON object per line when `LOG_JSON=true`: `ts`, `level`, `logger`,
  `msg`, plus any `extra` fields and `exc_info`. `configure_logging` replaces the root handlers.
  Uvicorn's own access lines are still printed in its default format next to the app's logs.
* Log events emitted by the code:

| Event | Fields |
|---|---|
| `http_request` | `request_id, method, path, status, duration_ms` |
| `unhandled_error` | `request_id, path` + `exc_info` |
| `invoice_processed` | `invoice_id, status, route, exception_codes, agent` |
| `invoice_failed` (WARNING) | `invoice_id, error` |
| `invoice_approved` / `invoice_rejected` | `invoice_id, approver` |
| `extractor_crashed`, `agent_failed` | `invoice_id` + `exc_info` |
| `ledger_register_failed` (WARNING) | `invoice_id, error` |
| `tool_erp_error` (WARNING) | `tool, error` |
| `llm_call_failed` (ERROR) | `invoice_ref, error` |
| `agent_max_iterations` (WARNING) | `invoice_ref, max` |
| `azure_di_failed` | exception |

* Captured example: `{"ts": "2026-12-03T12:17:52.403845+00:00", "level": "INFO", "logger":
  "invoice_agent.pipeline", "msg": "invoice_processed", "invoice_id": "inv_b32e36a2419c", "status":
  "pending_review", "route": "human_review", "exception_codes": ["PRICE_VARIANCE"], "agent":
  "policy-agent"}`
* **Gap:** the `request_id` is only on `http_request` / `unhandled_error`. It is not propagated
  into pipeline logs. Correlate by time or by `invoice_id`.

### 10.3 Audit trail

* Stored on each `InvoiceRecord.audit` as `AuditEvent(at, actor, action, detail)`. It is
  append-only by convention (the code only ever appends).
* Actions: `received`, `extracted`, `vendor_resolved_by_name`, `agent_error`, `routed`, `failed`,
  `approved`, `rejected`.
* Read it with `GET /invoices/{id}/audit`, or the full record with `GET /invoices/{id}` (also
  includes `tool_calls`).
* It lives **in memory only**. Persist it before any real use.

### 10.4 Health checks

`GET /health` always returns 200 with the active components. It does **not** check ERP or Azure
reachability, so it is a liveness check, not a readiness check.

### 10.5 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `/health` shows `offline-heuristic` / `policy-agent` although you set Azure values | `auto` mode needs **both** endpoint and key; or `.env` is not in the process's working directory | Set both; run from the repo root, or export the variables; use `EXTRACTOR_MODE=azure` / `AGENT_MODE=llm` to fail fast |
| Startup error `AGENT_MODE=llm but AZURE_OPENAI_ENDPOINT/AZURE_OPENAI_API_KEY are not set` | Forced mode without keys | Provide keys, or use `auto` / `policy` |
| Startup error `EXTRACTOR_MODE=azure but AZURE_DI_ENDPOINT/KEY are not set` | Same, for DI | Provide keys, or `auto` / `offline` |
| Startup validation error on `agent_max_iterations` | Value outside 1 to 50 | Use 1 to 50 |
| 422 "Offline extractor only supports UTF-8 text or JSON documents..." | PDF or image uploaded without DI | Configure Azure DI, or send the text layer |
| 422 "ERP unavailable: ERP request failed: ..." | `ERP_MODE=http` with an unreachable `ERP_BASE_URL` (the default points at port 8000) | Fix the URL or port, or use `ERP_MODE=memory` |
| Every re-upload is `DUPLICATE_INVOICE` | The in-memory ledger keeps every routed invoice, including pending ones | Expected. Restart, or reject the earlier copy (memory ERP only) |
| A corrected re-submission is still a duplicate in `ERP_MODE=http` | `HttpERPClient` has no `unregister_invoice`, so reject cannot clear the ledger | Add an unregister endpoint and method, or handle it in the real ERP |
| Structured JSON / text submissions fail or are odd with DI configured | All documents go to DI when it is active | Use `EXTRACTOR_MODE=offline` for pre-extracted JSON |
| DI invoices all get `EXTRACTION_INCOMPLETE` (currency) | DI returned no currency code on `InvoiceTotal` | Extend the mapping (for example, default to the PO or vendor currency) |
| DI invoices all get `VENDOR_UNKNOWN` | `VendorTaxId` set `vendor_id` to a tax ID, so name lookup was skipped; or the name differs from the vendor master | Map tax IDs in the ERP, change `vendor_id_field`, or add fuzzy matching |
| `LOW_CONFIDENCE` never appears offline | Offline confidences are 0.95 / 0.80, both above 0.70 | Expected; tune `MIN_EXTRACTION_CONFIDENCE` |
| Layout-C invoice gets `VENDOR_UNKNOWN` / `EXTRACTION_INCOMPLETE: vendor_id` | The vendor name does not match the master exactly after normalisation | Fix the vendor master name, or add an alias or fuzzy lookup |
| All invoices lost after restart | In-memory store and ledger | Expected; implement a persistent `InvoiceStore` / ERP |
| `make eval` numbers differ from `reports/` | A `.env` in the working directory changed tolerances (the CLI reads `.env`) | Remove or rename `.env`, or set the variables explicitly |
| 413 on a large PDF | 10 MB hard limit (`MAX_UPLOAD_BYTES`) | Constant in `api/app.py` |
| A 500 with `request_id` | Unhandled exception in a route | Search the logs for `unhandled_error` with that `request_id` |

### 10.6 Scaling considerations

* **State is per process.** `InvoiceStore` and `InMemoryERP` live in memory. Running more than one
  uvicorn worker or replica would split the queue and the duplicate ledger. Scale-out first needs a
  shared database store and a real ERP / ledger.
* **The duplicate check is not atomic.** Check (during matching) and register (after routing) are
  separate steps without a lock. Two concurrent submissions of the same invoice can both pass.
  Production needs a unique constraint or a lock on (vendor, normalised number).
* **Blocking work.** `POST /invoices` is a sync route and `/upload` uses `run_in_threadpool`, so
  extraction, LLM and ERP calls block a worker thread for their duration. Azure DI polling and
  multi-turn LLM loops can take seconds. Use a queue (accept → 202 → worker) for volume.
* **Memory.** `/upload` reads the whole body before checking the 10 MB limit.
* **LLM cost and latency.** Up to `AGENT_MAX_ITERATIONS` (8) model calls per invoice, each
  carrying the full message history and tool schemas. The policy agent costs nothing and is the
  same final authority, so the LLM can be reserved for explanations or for exceptions only.
* **ERP client.** `HttpERPClient` uses a 10 s timeout and 2 transport-level retries (connection
  errors only, not HTTP 5xx).

---

## 11. Security, limitations, known issues and roadmap

### 11.1 Security posture (as built)

| Area | State |
|---|---|
| Authentication / authorization | **None** on any endpoint, including approve/reject and `POST /erp/posted-invoices`. `approver` is a free-text field |
| Segregation of duties | None. Nothing stops the submitter from approving, and nothing checks the approver against `approver_role` |
| Secrets | `SecretStr` for API keys; `.env` is git-ignored and docker-ignored; `.env.example` has blank keys |
| Input validation | pydantic models with length limits; 10 MB upload cap; strict tool argument validation; URL-encoded ERP path ids |
| Container | Non-root user, slim base, no dev deps |
| CI | `permissions: contents: read` |
| Prompt injection | Invoice text reaches the LLM inside the user JSON. The guardrail means injected text cannot cause an auto-approval that the policy rejects, but it can influence the reason text and cause extra escalations |
| Mock ERP | `/erp` is mounted on the same public app. Anyone can read vendors and POs, and can write ledger entries (which can force false duplicates) |
| PII / data | Invoices and audit data are held in process memory and returned in full by the API |

### 11.2 Limitations and known issues

**From the README (confirmed in code):**

* In-memory storage.
* No partial-invoicing check against quantities already invoiced.
* The offline extractor is not OCR.
* No live Azure tests.
* No auth.
* No FX conversion.

**Found in this review (from reading and running the code):**

1. With DI active, every document, including JSON and text, goes to DI (Section 6.4).
2. The DI mapping only gets currency from `InvoiceTotal`, and `VendorTaxId` blocks name enrichment
   (Section 4.1).
3. `HttpERPClient` lacks `unregister_invoice`, so reject does not clear the ledger in http mode.
4. The duplicate check and ledger registration are not atomic (Section 10.6).
5. `normalize_invoice_number` strips a leading `IN` from any number (`INDIA-5` → `DIA5`). This could
   cause false duplicate matches across numbers that differ only in that prefix.
6. An ERP outage returns **422** (the failed record's status), not 503.
7. `request_id` is not attached to pipeline logs.
8. `/health` is liveness only.
9. `HIGH_VALUE` ignores currency (25,000 EUR = 25,000 USD).
10. `MISSING_PO` returns early, so line, currency and receipt issues are not reported for invoices
    without a PO.
11. Auto-approval records a decision only. Nothing posts to the ERP or schedules a payment.
12. The evaluation CLI reads `.env`.
13. Some "unrecoverable" synthetic documents are unchanged.
14. `make clean`'s `**/__pycache__` is not recursive in `sh`.

### 11.3 Prioritized roadmap to production

| Priority | Item | Why |
|---|---|---|
| P0 | AuthN/Z (identity provider), role check `approver ∈ approver_role`, segregation of duties; move `/erp` off the public app | Approvals are money decisions |
| P0 | Persistent `InvoiceStore` and audit (append-only table), real ERP client implementing `ERPClient`, idempotent ledger registration with a unique key | State loss, races |
| P0 | Labeled sample of real invoices; measure Azure DI field accuracy and tune `MIN_EXTRACTION_CONFIDENCE` | The current accuracy is synthetic |
| P1 | Fix the DI mapping gaps (currency fallback, configurable vendor-id field, fuzzy vendor match) and per-content-type extractor routing | Section 4.1 / 6.4 |
| P1 | Partial invoicing (cumulative invoiced qty per PO line), FX-aware high value, credit-note flow instead of a blanket `INVALID_LINE` | Real AP cases |
| P1 | Async intake queue, readiness probe that checks ERP and Azure, request-id propagation, metrics (touchless %, override rate, false auto-approvals from audits) | Operations |
| P2 | Evaluate the LLM agent offline (`--agent llm`) and measure the override rate and reason quality; consider the LLM for explanations only | Cost vs value |
| P2 | Vendor-specific DI custom models for high-volume layouts | Accuracy |

**Phased rollout** (as recommended in the README, unchanged):

1. **Shadow mode, 4 to 6 weeks.** Run next to the manual process, post nothing. Hand-label a
   stratified sample and measure field accuracy, routing precision and recall, and false
   auto-approvals against what AP did. Tune tolerances and confidence.
2. **Assisted mode.** Pre-fill the clerk's screen with fields, the match and the reason. Clerks
   still click approve. Track the override rate.
3. **Limited touchless.** Auto-approve for vendors with clean history and invoices under a low cap
   (for example $5k). Keep the duplicate and vendor-master checks strict. Audit a random weekly
   sample.
4. **Scale.** Raise the cap and widen vendor coverage while false auto-approvals stay at 0 in
   audits. Add DI custom models.

Exit criteria for each phase should be stated in terms of the KPIs in Section 1.3, measured on
**real** labeled data.

---

## 12. Resume to repository mapping and interview prep

### 12.1 Claims vs evidence

The resume bullet claims **96% field accuracy, 72% touchless, 5 days → under 1 day, on 400
invoices**. The README itself calls the first three "pilot targets, not results from this
repository."

| Resume claim | Where it lives in code | Honest measured value in this repo |
|---|---|---|
| Agentic invoice-to-pay with Azure OpenAI function calling | `agent/llm_agent.py`, `agent/tools.py` (7 tools, validated schemas, iteration guard) | Implemented and unit-tested with **scripted fakes**. **Not evaluated** against a live model |
| Azure AI Document Intelligence extraction | `extraction/azure_di.py` (`prebuilt-invoice` mapping) | Implemented and tested with a **fake document**. No live DI call in tests or evaluation |
| 3-way match PO/GRN/invoice against ERP APIs | `matching/engine.py`, `erp/*` | Implemented. 32 matching tests + 20 QA regressions. The ERP is a mock (memory or HTTP) |
| "400 invoices" | `generate_dataset(400, 7)`; `make eval` | 400 **synthetic** invoices (11 scenarios, 3 layouts, 12% OCR noise) |
| "96% field accuracy" | `evaluation/metrics.py`, `run.py` | **99.7%** on synthetic text with the offline heuristic extractor (90.5% on unrecoverable noise). Not a DI measurement. 96% is not measured anywhere |
| "72% touchless" | `run.py` touchless rate | **55.0%** (220/400). The benchmark caps touchless at 56.5% (seed 7), so 72% cannot be tested here. Other seeds: 54.75% to 59.5% |
| "5 days → under 1 day" | `CycleTimeModel` | **Simulated:** 0.64 days mean (p90 1.6) vs an **assumed** manual Exp(mean 5) giving 5.04 days. Both sides are model outputs, not measurements |
| Exceptions routed with reasons | `routing.py`, `pipeline.py` | 100% routing recall, 96.7% precision, 0 false auto-approvals (synthetic) |
| Beats RPA | `evaluation/baseline.py` | 55.0% vs 26.8% touchless; 0 vs 5 false auto-approvals (against a deliberately simple baseline) |
| Production-grade (FastAPI, Docker, CI) | `api/app.py`, `Dockerfile`, `ci.yml` | API, Docker and CI exist. Storage is in memory with no auth, so it is not production-ready |

**Suggested honest phrasing:** "Built an agentic invoice-to-pay prototype (Azure OpenAI
tool-calling + Document Intelligence, 3-way match, FastAPI). On a 400-invoice synthetic benchmark
it reached 55% touchless (max possible 56.5%) with 0 false auto-approvals and 100% exception
recall, vs 27% touchless for a rule-based RPA baseline. Simulated cycle time was under 1 day vs an
assumed 5-day manual process."

### 12.2 Likely interview questions (answers grounded in code)

1. **How do you stop the LLM from approving a bad invoice?**
   Three layers:
   * `route_to_approver` refuses `auto_approve` before `run_three_way_match`.
   * The pipeline recomputes the policy decision with `decide_route`.
   * `enforce_policy` overrides any agent auto-approval that the policy would send to review, and
     tags it `+policy_override`.

   The LLM can only escalate.

2. **Then why use an LLM at all?**
   For orchestration (choosing lookups), handling messy inputs, and writing reviewer-friendly
   reasons when it escalates. The deterministic `PolicyAgent` drives the same tools and is the
   offline fallback and the evaluation reference.

3. **What happens if the model loops or the API is down?**
   * The loop is capped at `AGENT_MAX_ITERATIONS` (default 8, range 1 to 50).
   * There is a per-turn cap of 8 tool calls.
   * The model gets one nudge if it replies with text only.
   * API exceptions break the loop.

   With no decision, the pipeline routes to human review with `AGENT_NO_DECISION` plus the policy
   codes, and the role falls back to `ap_clerk`.

4. **How are tool calls validated?**
   Each tool has a pydantic args model with `extra="forbid"`, and its JSON schema (with
   `additionalProperties: false`) is generated from that model. Bad JSON, non-objects, unknown
   tools, wrong types, bad enums and short reasons all return `{"error": ...}` to the model so it
   can retry. Every call is recorded in the audit (`tool_calls`).

5. **Walk me through the 3-way match.**
   Vendor checks, duplicates, header arithmetic, per-line sanity, then PO existence (early return
   if missing), PO status, vendor and currency vs PO, GRN existence, then per-SKU checks: not on
   PO, price over `max(2%, 0.50)`, qty over ordered, qty over received. It returns **all** issues.

6. **Why aggregate by SKU, and why lowest PO price and highest billed price?**
   Splitting lines must not dodge the quantity check. Taking the most conservative price on each
   side means billing everything at the most expensive PO line's price cannot pass. This was QA
   fix #4.

7. **How does duplicate detection work?**
   Same vendor and the same normalised invoice number (case, punctuation, `INV`/`BILL` prefix and
   leading zeros removed), or same vendor + PO + total + date. Every routed invoice is registered
   in the ledger, and rejected ones are unregistered (in-memory ERP). RPA missed 5 reformatted
   duplicates; the pipeline missed none.

8. **What did QA find?**
   * Inflated line amounts with a correct unit price passed.
   * A missing price or quantity skipped the checks.
   * Negative lines could net down quantities.
   * Duplicate SKUs on a PO were mishandled.
   * NaN amounts, deep-JSON recursion and zero PO prices caused crashes.
   * ERP path ids were not URL-encoded.
   * An extractor crash produced a 500 with no record.

   Each has a regression test in `test_qa_regressions.py`.

9. **Your field accuracy is 99.7%. Why not believe it?**
   The generator and the heuristic parser were written together, on text rather than scans. On
   unrecoverable noise it drops to 90.5%. It says nothing about Azure DI on real PDFs. The plan is
   a labeled real sample during shadow mode.

10. **Why is touchless only 55% when the target was 72%?**
    174/400 synthetic invoices are labeled as exceptions, so the ceiling is 56.5%. The pipeline
    reaches 55% with its 6 extra escalations, all on unrecoverable OCR damage. 72% depends on the
    real exception mix.

11. **How was "5 days to under 1 day" derived?**
    From `CycleTimeModel`, which uses assumed distributions: touchless uniform 0.05 to 0.5 days;
    reviewed Exp(1.0) + 0.1; RPA unexplained Exp(1.5) + 0.25; manual Exp(5.0). Common random
    numbers per invoice. It is a simulation, and I would not claim it as measured.

12. **What is the precision / recall trade-off?**
    The positive class is "needs review". Recall is 100%: no exception was auto-approved.
    Precision is 96.7%: 6 needless reviews. In AP a false auto-approval costs money and a false
    review costs minutes, so the system is tuned for recall and the guardrail is asymmetric.

13. **How would you take this to production?**
    * Auth and segregation of duties.
    * A persistent store and audit.
    * A real ERP adapter and an atomic duplicate ledger.
    * An async queue.
    * A readiness probe.
    * DI mapping fixes.
    * Partial-invoicing and FX rules.

    Then shadow → assisted → limited touchless → scale, gated on false auto-approvals staying at 0.

14. **How do you handle a PDF without Azure?**
    You don't: the offline extractor needs UTF-8 text or JSON and returns 422 with a stored
    `failed` record. With DI configured, every document goes through `prebuilt-invoice`.

15. **What is in the audit trail?**
    `received` (content type, bytes), `extracted` (extractor, min confidence, warnings),
    `vendor_resolved_by_name`, `agent_error`, `routed` (route, reason, role, codes, tool-call
    count), `failed`, `approved` (approver, comment) and `rejected` (approver, reason). The full
    tool-call list is also kept on the record.

16. **How is the API made robust?**
    * Request-id middleware with JSON 500s.
    * 404 / 409 / 422 / 413 / 400 mappings.
    * Failed documents are kept with their id.
    * Approve/reject transitions run under a lock.
    * Deep copies on store reads.

17. **What is a weakness you would fix first?**
    Concurrency and persistence. The duplicate check and ledger registration are not atomic, and
    the store is per process, so the service cannot scale horizontally yet.

---

## Appendix A: README versus code discrepancies

> **Status (2026-12-03):** items 1–4 have been corrected in the README. Items 5–7 are minor and
> remain as documented here.

| # | README says | Code / measured reality |
|---|---|---|
| 1 | The 6 false positives are "5 transposed totals, caught as `TOTAL_MISMATCH`, and 1 dropped PO line" | Diffing each document against its truth shows **3 transposed totals** (SYN-0002, -0165, -0220), **2 dropped item rows** (SYN-0092, -0221), both `TOTAL_MISMATCH`, and 1 dropped PO line (SYN-0151, `MISSING_PO`). The code count (5 TOTAL_MISMATCH + 1 MISSING_PO) is right; the cause of 2 of them is misdescribed |
| 2 | "Set `AZURE_DI_ENDPOINT` and `AZURE_DI_KEY` to turn on Document Intelligence for PDF and image uploads" | When DI is active, `build_extractor` returns only the DI extractor, so **all** documents (text uploads and the `invoice` JSON on `POST /invoices`) go to DI. There is no fallback by content type |
| 3 | "The mapping also reads `VendorTaxId` if your documents carry one" (presented as a helpful extra) | Setting `vendor_id` from `VendorTaxId` skips name enrichment, so unless the ERP keys vendors by tax ID the result is `VENDOR_UNKNOWN` |
| 4 | Error handling list: 404, 409, 422, 413 | Also **400** for an empty upload body. An ERP outage also surfaces as **422** (the failed-record path), which the README does not mention |
| 5 | "12% of documents get OCR noise. About 70% of the noise is recoverable" | Constants match (0.12, 0.30 unrecoverable), but duplicates are never noised, and 2 of 14 "unrecoverable" seed-7 documents were left unchanged. Seed 7 actual: 58 noisy (14.5%), 44 recoverable (75.9% of noisy) |
| 6 | Rejected invoices can be resubmitted without a duplicate flag (pipeline behavior, tested) | Only with `InMemoryERP`. `HttpERPClient` has no `unregister_invoice` |
| 7 | `HIGH_VALUE` → `ap_manager` (exceptions table) | True only when no higher-priority code is present (first-match priority: duplicate > vendor > purchasing > manager > clerk). Not wrong, but the table omits the priority |

Everything else checked matches the code: the test count (138), tolerances and defaults, the
exception table roles, the health example, the price-variance example reason, the results table,
the 56.5% cap, 90.5% unrecoverable accuracy and the 5.04-day manual figure.

## Appendix B: Quick reference card

```bash
make install && make test && make lint     # 138 passed; ruff clean
make serve                                 # :8000, offline, demo ERP (seed 7)
curl localhost:8000/health
curl -X POST "localhost:8000/invoices/upload?filename=x.txt" -H "content-type: text/plain" \
     --data-binary @examples/price_variance_layout_b.txt
curl "localhost:8000/invoices?status=pending_review"
curl -X POST localhost:8000/invoices/<id>/approve -H "content-type: application/json" -d '{"approver":"me"}'
make data && make eval                     # synthetic data + reports/
```

| Default | Value |
|---|---|
| Price tolerance | max(2% of PO price, 0.50 per unit) |
| Qty tolerance | 0% |
| Header / line arithmetic | ±1.00 (line: max(1.00, qty×0.005)) |
| High value | ≥ 25,000 → `ap_manager` |
| Min confidence | 0.70 |
| LLM iterations / per-turn calls | 8 / 8 |
| Upload limit | 10 MB |
