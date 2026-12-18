"""Tests for GlpiMaintenanceAdapter (mocked GLPI 10 REST API) and MCP integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from maintidoc.glpi_adapter import GlpiMaintenanceAdapter
from maintidoc.maintenance import ApprovalRequired, MaintenanceAdapter
from maintidoc.mcp_client import call_tool
from maintidoc.mcp_server import create_mcp_server


class FakeGlpiTransport:
    """In-memory mock of GLPI 10 /apirest.php endpoints."""

    def __init__(self) -> None:
        self.sessions = 0
        self.expire_next_auth = False
        self.next_ticket_id = 100
        self.created_tickets: list[dict[str, Any]] = []
        self.linked_items: list[dict[str, Any]] = []
        self.tickets: list[dict[str, Any]] = [
            {
                "2": 42,
                "1": "[ME5024-01] Événement 55 SMART sur disque SFF",
                "12": 2,
                "15": "2026-12-01 10:00:00",
                "21": "Disque logement 7",
            }
        ]
        self.assets: dict[str, tuple[str, int]] = {"ME5024-01": ("NetworkEquipment", 7)}

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.headers.get("App-Token") != "test-app-token":
            return httpx.Response(401, json=["ERROR_APP_TOKEN_PARAMETERS_MISSING"])

        if path.endswith("/initSession"):
            if request.headers.get("Authorization") != "user_token test-user-token":
                return httpx.Response(401, json=["ERROR_WRONG_APP_TOKEN_PARAMETER"])
            self.sessions += 1
            return httpx.Response(200, json={"session_token": f"sess-{self.sessions}"})

        if path.endswith("/killSession"):
            return httpx.Response(200, json=True)

        if self.expire_next_auth:
            self.expire_next_auth = False
            return httpx.Response(401, json=["ERROR_SESSION_TOKEN_INVALID"])

        if not request.headers.get("Session-Token", "").startswith("sess-"):
            return httpx.Response(401, json=["ERROR_SESSION_TOKEN_INVALID"])

        if "/search/NetworkEquipment" in path:
            val = (request.url.params.get("criteria[0][value]") or "").upper()
            if val in self.assets and self.assets[val][0] == "NetworkEquipment":
                return httpx.Response(200, json={"data": [{"1": val, "2": self.assets[val][1]}]})
            return httpx.Response(200, json={"data": []})

        if "/search/Computer" in path or "/search/Peripheral" in path:
            return httpx.Response(200, json={"data": []})

        if "/search/Ticket" in path:
            return httpx.Response(200, json={"data": self.tickets})

        if path.endswith("/Ticket") and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            self.next_ticket_id += 1
            tid = self.next_ticket_id
            self.created_tickets.append({"id": tid, **body["input"]})
            self.tickets.append({
                "2": tid,
                "1": body["input"]["name"],
                "12": 1,
                "15": "2026-12-06 14:00:00",
                "21": body["input"]["content"],
            })
            return httpx.Response(201, json={"id": tid, "message": "Item Successfully Added"})

        if "/Item_Ticket" in path and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            self.linked_items.append(body["input"])
            return httpx.Response(201, json={"id": 1})

        return httpx.Response(404, json=["NOT_FOUND"])


def _build_glpi(tmp_path: Path) -> tuple[GlpiMaintenanceAdapter, FakeGlpiTransport]:
    fake = FakeGlpiTransport()
    client = httpx.Client(transport=httpx.MockTransport(fake.handler))
    adapter = GlpiMaintenanceAdapter(
        base_url="http://glpi.local",
        app_token="test-app-token",
        user_token="test-user-token",
        state_db=tmp_path / "glpi_state.sqlite3",
        client=client,
    )
    return adapter, fake


def test_glpi_adapter_protocol_reads_and_session_refresh(tmp_path: Path) -> None:
    adapter, fake = _build_glpi(tmp_path)
    try:
        assert isinstance(adapter, MaintenanceAdapter)
        assert adapter.source_name == "glpi"
        assert adapter.real_system_connected is True

        open_res = adapter.get_open_tickets("ME5024-01")
        assert open_res["source"] == "glpi"
        assert open_res["real_system_connected"] is True
        assert open_res["items"][0]["ticket_id"] == "GLPI-42"

        # Simulate expired Session-Token: adapter must re-init transparently
        fake.expire_next_auth = True
        hist = adapter.get_equipment_history("ME5024-01")
        assert fake.sessions == 2
        assert hist["equipment_id"] == "ME5024-01"
        assert len(hist["items"]) == 1
    finally:
        adapter.close()


def test_glpi_hitl_approval_idempotency_and_asset_linking(tmp_path: Path) -> None:
    adapter, fake = _build_glpi(tmp_path)
    try:
        # Unapproved creation must fail BEFORE contacting GLPI POST /Ticket
        with pytest.raises(ApprovalRequired):
            adapter.create_ticket(
                equipment_id="ME5024-01",
                title="Panne PSU 1",
                description="Événement 551",
                idempotency_key="idem-glpi-1",
                approval_token="forged-token",
            )
        assert len(fake.created_tickets) == 0

        token = adapter.approve_draft(
            equipment_id="ME5024-01",
            title="Panne PSU 1",
            description="Événement 551",
            idempotency_key="idem-glpi-1",
            approved_by="approver (approver)",
        )
        # Tampered draft with valid token must fail
        with pytest.raises(ApprovalRequired):
            adapter.create_ticket(
                equipment_id="ME5024-01",
                title="Panne PSU 2 (tampered)",
                description="Événement 551",
                idempotency_key="idem-glpi-1",
                approval_token=token,
            )
        assert len(fake.created_tickets) == 0

        # Valid approved creation -> creates ticket + links NetworkEquipment #7
        created = adapter.create_ticket(
            equipment_id="ME5024-01",
            title="Panne PSU 1",
            description="Événement 551",
            idempotency_key="idem-glpi-1",
            approval_token=token,
        )
        assert created["source"] == "glpi"
        assert created["real_system_connected"] is True
        assert created["created"] is True
        assert created["ticket"]["ticket_id"] == "GLPI-101"
        assert len(fake.created_tickets) == 1
        assert fake.linked_items == [{"tickets_id": 101, "itemtype": "NetworkEquipment", "items_id": 7}]

        # Idempotent replay returns existing ticket without creating a second GLPI ticket
        replay = adapter.create_ticket(
            equipment_id="ME5024-01",
            title="Panne PSU 1",
            description="Événement 551",
            idempotency_key="idem-glpi-1",
            approval_token=token,
        )
        assert replay["created"] is False
        assert replay["ticket"]["ticket_id"] == "GLPI-101"
        assert len(fake.created_tickets) == 1

        # Reusing the same idempotency key with different content fails
        with pytest.raises(ValueError):
            adapter.create_ticket(
                equipment_id="ME5024-01",
                title="Autre titre",
                description="Événement 551",
                idempotency_key="idem-glpi-1",
                approval_token=token,
            )
    finally:
        adapter.close()


def test_glpi_adapter_through_mcp_server(tmp_path: Path) -> None:
    adapter, _fake = _build_glpi(tmp_path)
    try:
        server = create_mcp_server(adapter)
        res = call_tool(server, "get_open_tickets", {"equipment_id": "ME5024-01"})
        assert res["source"] == "glpi"
        assert res["real_system_connected"] is True
        assert res["items"][0]["ticket_id"] == "GLPI-42"

        token = adapter.approve_draft(
            equipment_id="ME5024-01",
            title="Test MCP GLPI",
            description="Créé via MCP",
            idempotency_key="mcp-glpi-key",
            approved_by="approver (approver)",
        )
        created = call_tool(
            server,
            "create_ticket",
            {
                "equipment_id": "ME5024-01",
                "title": "Test MCP GLPI",
                "description": "Créé via MCP",
                "idempotency_key": "mcp-glpi-key",
                "approval_token": token,
            },
        )
        assert created["source"] == "glpi"
        assert created["created"] is True
        assert created["ticket"]["ticket_id"].startswith("GLPI-")
    finally:
        adapter.close()
