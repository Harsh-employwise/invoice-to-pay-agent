from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import LAYOUT_A
from invoice_agent.api.app import create_app
from invoice_agent.erp import ERPError, HttpERPClient


@pytest.fixture
def client(processor, settings):
    app = create_app(settings, processor=processor)
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["agent"] == "policy-agent"
    assert body["extractor"] == "offline-heuristic"
    assert "x-request-id" in r.headers


def test_request_id_is_propagated(client):
    r = client.get("/health", headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123"


def test_submit_text_then_get_and_audit(client):
    r = client.post("/invoices", json={"document_text": LAYOUT_A, "filename": "a.txt"})
    assert r.status_code == 201, r.text
    rec = r.json()
    assert rec["status"] == "auto_approved"
    assert rec["decision"]["route"] == "auto_approve"
    got = client.get(f"/invoices/{rec['id']}")
    assert got.status_code == 200 and got.json()["id"] == rec["id"]
    audit = client.get(f"/invoices/{rec['id']}/audit").json()
    assert [e["action"] for e in audit] == ["received", "extracted", "routed"]


def test_submit_structured_invoice(client):
    payload = {
        "invoice": {
            "invoice_number": "J-77",
            "vendor_id": "V1",
            "po_number": "PO-1",
            "currency": "USD",
            "total": "200.00",
            "lines": [{"sku": "SKU-A", "quantity": "10", "unit_price": "20.00"}],
        }
    }
    r = client.post("/invoices", json=payload)
    assert r.status_code == 201
    assert r.json()["status"] == "auto_approved"


def test_submit_validation(client):
    assert client.post("/invoices", json={}).status_code == 422
    both = {"document_text": "x", "invoice": {"invoice_number": "1"}}
    assert client.post("/invoices", json=both).status_code == 422


def test_review_approve_reject_flow(client):
    doc = LAYOUT_A.replace(
        "Unit Price | Amount\nSKU-A | Widget | 10 | 20.00",
        "Unit Price | Amount\nSKU-A | Widget | 10 | 25.00",
    )
    doc = doc.replace(
        "SKU-A | Widget | 10 | 25.00 | 200.00", "SKU-A | Widget | 10 | 25.00 | 250.00"
    )
    doc = doc.replace("Subtotal: 700.00", "Subtotal: 750.00").replace(
        "Total Due: 700.00", "Total Due: 750.00"
    )
    rec = client.post("/invoices", json={"document_text": doc}).json()
    assert rec["status"] == "pending_review"
    assert "PRICE_VARIANCE" in rec["decision"]["exception_codes"]
    assert rec["decision"]["approver_role"] == "purchasing_buyer"
    assert "SKU-A" in rec["decision"]["reason"]

    pending = client.get("/invoices", params={"status": "pending_review"}).json()
    assert [p["id"] for p in pending] == [rec["id"]]

    assert client.post(f"/invoices/{rec['id']}/approve", json={}).status_code == 422
    ok = client.post(f"/invoices/{rec['id']}/approve", json={"approver": "jane", "comment": "ok"})
    assert ok.status_code == 200 and ok.json()["status"] == "approved"
    again = client.post(f"/invoices/{rec['id']}/reject", json={"approver": "bob", "reason": "nope"})
    assert again.status_code == 409


def test_reject(client):
    doc = LAYOUT_A.replace("PO Number: PO-1", "PO Number: PO-404")
    rec = client.post("/invoices", json={"document_text": doc}).json()
    r = client.post(f"/invoices/{rec['id']}/reject", json={"approver": "jane", "reason": "No PO"})
    assert r.status_code == 200
    assert r.json()["status"] == "rejected"
    assert r.json()["audit"][-1]["detail"]["reason"] == "No PO"


def test_approve_touchless_conflict(client):
    rec = client.post("/invoices", json={"document_text": LAYOUT_A}).json()
    r = client.post(f"/invoices/{rec['id']}/approve", json={"approver": "jane"})
    assert r.status_code == 409


def test_not_found(client):
    assert client.get("/invoices/nope").status_code == 404
    assert client.post("/invoices/nope/approve", json={"approver": "x"}).status_code == 404


def test_raw_upload(client):
    r = client.post(
        "/invoices/upload",
        params={"filename": "a.txt"},
        content=LAYOUT_A.encode(),
        headers={"content-type": "text/plain; charset=utf-8"},
    )
    assert r.status_code == 201, r.text
    assert r.json()["source_filename"] == "a.txt"


def test_upload_errors(client):
    assert client.post("/invoices/upload", content=b"").status_code == 400
    r = client.post(
        "/invoices/upload", content=b"\xff\xfe%PDF", headers={"content-type": "application/pdf"}
    )
    assert r.status_code == 422
    assert r.json()["detail"]["invoice_id"].startswith("inv_")


def test_mock_erp_endpoints(client):
    assert client.get("/erp/vendors/V1").json()["vendor_id"] == "V1"
    assert client.get("/erp/vendors/NOPE").status_code == 404
    assert client.get("/erp/purchase-orders/PO-1").json()["po_number"] == "PO-1"
    assert len(client.get("/erp/goods-receipts", params={"po_number": "PO-1"}).json()) == 1
    assert (
        client.get("/erp/vendors", params={"name": "Vendor V1 Inc."}).json()[0]["vendor_id"] == "V1"
    )


def test_http_erp_client_against_mock_router(client, settings):
    http = HttpERPClient(
        "http://testserver/erp", client=TestClient(client.app, base_url="http://testserver/erp")
    )
    assert http.get_vendor("V1").vendor_id == "V1"
    assert http.get_vendor("NOPE") is None
    assert http.get_purchase_order("PO-1").lines[0].sku == "SKU-A"
    assert http.get_goods_receipts("PO-1")[0].po_number == "PO-1"
    assert http.find_vendor_by_name("Vendor V3 Inc.").vendor_id == "V3"
    from invoice_agent.models import PostedInvoice

    http.register_invoice(PostedInvoice(invoice_ref="r1", vendor_id="V1", invoice_number="9"))
    assert [p.invoice_ref for p in http.list_posted_invoices("V1")] == ["r1"]


def test_http_erp_client_errors():
    def handler(request):
        return httpx.Response(500)

    c = HttpERPClient(
        "http://erp",
        client=httpx.Client(base_url="http://erp", transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ERPError):
        c.get_vendor("V1")

    def refuse(request):
        raise httpx.ConnectError("refused")

    c2 = HttpERPClient(
        "http://erp",
        client=httpx.Client(base_url="http://erp", transport=httpx.MockTransport(refuse)),
    )
    with pytest.raises(ERPError):
        c2.get_purchase_order("PO-1")


def test_app_boots_with_seeded_demo_data():
    from invoice_agent.config import Settings

    app = create_app(Settings(_env_file=None, seed_demo_data=True, log_json=False))
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    assert len(c.get("/erp/vendors").json()) == 30
