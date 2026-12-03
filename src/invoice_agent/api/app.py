"""FastAPI service: invoice intake, status, human approval, audit trail, mock ERP, health."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Annotated

from fastapi import Body, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from invoice_agent import __version__
from invoice_agent.agent import build_agent
from invoice_agent.config import Settings, get_settings
from invoice_agent.erp import HttpERPClient, InMemoryERP
from invoice_agent.erp.base import ERPClient
from invoice_agent.erp.mock_api import build_erp_router
from invoice_agent.extraction import build_extractor
from invoice_agent.logging_config import configure_logging
from invoice_agent.models import AuditEvent, Invoice, InvoiceRecord, InvoiceStatus
from invoice_agent.pipeline import InvalidTransition, InvoiceNotFound, InvoiceProcessor

logger = logging.getLogger("invoice_agent.api")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class SubmitInvoiceRequest(BaseModel):
    """Submit either raw document text (OCR/text layer) or an already-extracted invoice."""

    document_text: str | None = Field(default=None, max_length=1_000_000)
    invoice: Invoice | None = None
    filename: str | None = Field(default=None, max_length=255)

    @model_validator(mode="after")
    def _exactly_one(self) -> SubmitInvoiceRequest:
        if (self.document_text is None) == (self.invoice is None):
            raise ValueError("Provide exactly one of 'document_text' or 'invoice'.")
        return self


class ApproveRequest(BaseModel):
    approver: str = Field(min_length=1, max_length=120)
    comment: str | None = Field(default=None, max_length=2000)


class RejectRequest(BaseModel):
    approver: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=3, max_length=2000)


def _build_erp(settings: Settings) -> tuple[InMemoryERP, ERPClient]:
    """Return (mock ERP backing the /erp router, ERP client used by the pipeline)."""
    if settings.seed_demo_data:
        from invoice_agent.synthetic.generator import build_erp, generate_dataset

        mock = build_erp(generate_dataset(400, settings.demo_seed))
    else:
        mock = InMemoryERP()
    client: ERPClient = (
        mock if settings.erp_mode == "memory" else HttpERPClient(settings.erp_base_url)
    )
    return mock, client


def create_app(
    settings: Settings | None = None, processor: InvoiceProcessor | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    if processor is not None and isinstance(processor.erp, InMemoryERP):
        mock_erp = processor.erp  # expose the injected ERP through the mock router
    else:
        mock_erp, erp_client = _build_erp(settings)
        if processor is None:
            processor = InvoiceProcessor(
                build_extractor(settings), erp_client, build_agent(settings), settings
            )

    app = FastAPI(
        title="Invoice-to-Pay Agent",
        version=__version__,
        description="Agentic AP automation: extraction, 3-way match, human-in-the-loop routing.",
    )
    app.state.settings = settings
    app.state.processor = processor
    app.state.mock_erp = mock_erp
    app.include_router(build_erp_router(mock_erp))

    # --- middleware / error handling ------------------------------------------------
    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "unhandled_error", extra={"request_id": request_id, "path": request.url.path}
            )
            response = JSONResponse(
                {"detail": "Internal server error", "request_id": request_id}, status_code=500
            )
        response.headers["x-request-id"] = request_id
        logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - start) * 1000, 1),
            },
        )
        return response

    @app.exception_handler(InvoiceNotFound)
    async def _not_found(_: Request, exc: InvoiceNotFound) -> JSONResponse:
        return JSONResponse({"detail": f"Invoice {exc} not found"}, status_code=404)

    @app.exception_handler(InvalidTransition)
    async def _conflict(_: Request, exc: InvalidTransition) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    def _created(rec: InvoiceRecord) -> InvoiceRecord:
        if rec.status == InvoiceStatus.FAILED:
            raise HTTPException(
                422,
                detail={"message": rec.error, "invoice_id": rec.id},
            )
        return rec

    # --- routes ------------------------------------------------------------------------
    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "extractor": processor.extractor.name,
            "agent": processor.agent.name,
            "erp_mode": settings.erp_mode,
        }

    @app.post(
        "/invoices",
        response_model=InvoiceRecord,
        status_code=status.HTTP_201_CREATED,
        tags=["invoices"],
    )
    def submit_invoice(req: SubmitInvoiceRequest) -> InvoiceRecord:
        if req.invoice is not None:
            body, ctype = req.invoice.model_dump_json().encode(), "application/json"
        else:
            assert req.document_text is not None
            body, ctype = req.document_text.encode(), "text/plain"
        return _created(processor.process(body, ctype, filename=req.filename))

    @app.post(
        "/invoices/upload",
        response_model=InvoiceRecord,
        status_code=status.HTTP_201_CREATED,
        tags=["invoices"],
        openapi_extra={
            "requestBody": {
                "content": {
                    "application/pdf": {"schema": {"type": "string", "format": "binary"}},
                    "text/plain": {"schema": {"type": "string"}},
                },
                "required": True,
            }
        },
    )
    async def upload_invoice(
        request: Request,
        filename: Annotated[str | None, Query(max_length=255)] = None,
        content_type: Annotated[str, Header()] = "application/octet-stream",
    ) -> InvoiceRecord:
        body = await request.body()
        if not body:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty request body")
        if len(body) > MAX_UPLOAD_BYTES:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Document too large")
        ctype = content_type.split(";")[0].strip()
        rec = await run_in_threadpool(processor.process, body, ctype, filename)
        return _created(rec)

    @app.get("/invoices", response_model=list[InvoiceRecord], tags=["invoices"])
    def list_invoices(status_filter: InvoiceStatus | None = Query(None, alias="status")):
        return processor.store.list(status_filter)

    @app.get("/invoices/{invoice_id}", response_model=InvoiceRecord, tags=["invoices"])
    def get_invoice(invoice_id: str) -> InvoiceRecord:
        return processor.get(invoice_id)

    @app.get("/invoices/{invoice_id}/audit", response_model=list[AuditEvent], tags=["invoices"])
    def get_audit(invoice_id: str) -> list[AuditEvent]:
        return processor.get(invoice_id).audit

    @app.post("/invoices/{invoice_id}/approve", response_model=InvoiceRecord, tags=["approvals"])
    def approve(invoice_id: str, req: Annotated[ApproveRequest, Body()]) -> InvoiceRecord:
        return processor.approve(invoice_id, req.approver, req.comment)

    @app.post("/invoices/{invoice_id}/reject", response_model=InvoiceRecord, tags=["approvals"])
    def reject(invoice_id: str, req: Annotated[RejectRequest, Body()]) -> InvoiceRecord:
        return processor.reject(invoice_id, req.approver, req.reason)

    return app


def app_factory() -> FastAPI:
    """Entry point for ``uvicorn --factory invoice_agent.api.app:app_factory``."""
    return create_app()
