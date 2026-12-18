import anyio

import pytest
from mcp import Client

from maintidoc.maintenance import ApprovalRequired, LocalMaintenanceAdapter, suggest_maintenance_tool
from maintidoc.mcp_server import create_mcp_server


def test_local_adapter_history_open_tickets_and_audit(tmp_path):
    adapter = LocalMaintenanceAdapter(tmp_path / "maintenance.sqlite3")

    history = adapter.get_equipment_history("san-lab-2000")
    open_tickets = adapter.get_open_tickets("SAN-LAB-2000")

    assert history["source"] == "local_test_adapter"
    assert history["real_system_connected"] is False
    assert len(history["items"]) == 4
    assert [item["ticket_id"] for item in open_tickets["items"]] == ["INC-130", "INC-125"]
    with adapter._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] == 2


def test_ticket_requires_matching_approval_and_is_idempotent(tmp_path):
    adapter = LocalMaintenanceAdapter(tmp_path / "maintenance.sqlite3")
    draft = {
        "equipment_id": "SAN-LAB-2000",
        "title": "Review FC alert",
        "description": "Check the cited page and record current status.",
        "idempotency_key": "draft-123",
    }
    with pytest.raises(ApprovalRequired):
        adapter.create_ticket(**draft, approval_token="")

    token = adapter.approve_draft(**draft, approved_by="test-human")
    created = adapter.create_ticket(**draft, approval_token=token)
    replay = adapter.create_ticket(**draft, approval_token=token)

    assert created["created"] is True
    assert created["source"] == "local_test_adapter"
    assert replay["created"] is False
    assert replay["ticket"]["ticket_id"] == created["ticket"]["ticket_id"]
    assert len(adapter.get_open_tickets("SAN-LAB-2000")["items"]) == 3
    with pytest.raises(ValueError, match="different ticket draft"):
        adapter.create_ticket(
            **{**draft, "title": "Changed title"}, approval_token=token
        )


def test_approval_is_bound_to_draft_and_known_equipment(tmp_path):
    adapter = LocalMaintenanceAdapter(tmp_path / "maintenance.sqlite3")
    draft = {
        "equipment_id": "SAN-LAB-2000",
        "title": "Review alert",
        "description": "Synthetic test draft.",
        "idempotency_key": "draft-456",
    }
    token = adapter.approve_draft(**draft)
    with pytest.raises(ApprovalRequired):
        adapter.create_ticket(**{**draft, "description": "Changed after approval."}, approval_token=token)
    with pytest.raises(ValueError, match="known to the local test adapter"):
        adapter.approve_draft(**{**draft, "equipment_id": "UNKNOWN-1"})


def test_tool_suggestion_follows_user_request_without_auto_execution():
    assert suggest_maintenance_tool("Show the equipment history for SAN-LAB-2000") == "get_equipment_history"
    assert suggest_maintenance_tool("List open tickets for SAN-LAB-2000") == "get_open_tickets"
    assert suggest_maintenance_tool("Create a ticket") == "ticket_draft"
    assert suggest_maintenance_tool("What does AL-01 mean?") == "none"


@pytest.mark.anyio
async def test_mcp_tools_work_through_client_and_ticket_needs_human_token(tmp_path):
    adapter = LocalMaintenanceAdapter(tmp_path / "maintenance.sqlite3")
    server = create_mcp_server(adapter)
    with anyio.fail_after(8):
        async with Client(server) as client:
            tools = await client.list_tools()
            assert {tool.name for tool in tools.tools} == {
                "get_equipment_history", "get_open_tickets", "create_ticket"
            }
            schema = next(tool.input_schema for tool in tools.tools if tool.name == "create_ticket")
            assert set(schema["required"]) >= {
                "equipment_id", "title", "description", "idempotency_key", "approval_token"
            }

            history = await client.call_tool(
                "get_equipment_history", {"equipment_id": "SAN-LAB-2000"}
            )
            tickets = await client.call_tool(
                "get_open_tickets", {"equipment_id": "SAN-LAB-2000"}
            )
            assert history.is_error is False
            assert history.structured_content["source"] == "local_test_adapter"
            assert len(history.structured_content["items"]) == 4
            assert tickets.is_error is False
            assert len(tickets.structured_content["items"]) == 2

            draft = {
                "equipment_id": "SAN-LAB-2000",
                "title": "Review cited alarm",
                "description": "Local test draft only.",
                "idempotency_key": "mcp-draft-789",
            }
            denied = await client.call_tool(
                "create_ticket", {**draft, "approval_token": ""}
            )
            assert denied.is_error is True
            token = adapter.approve_draft(**draft, approved_by="test-human")
            approved = await client.call_tool(
                "create_ticket", {**draft, "approval_token": token}
            )
            assert approved.is_error is False
            assert approved.structured_content["created"] is True
            assert approved.structured_content["real_system_connected"] is False


def test_service_uses_real_mcp_transport_for_hitl_ticket_flow(tmp_path):
    from maintidoc.config import Settings
    from maintidoc.service import MaintiDocService
    from tests.test_ingestion_and_retrieval import BUNDLED_PDF, _FakeEncoders
    from tests.test_agent_and_service import _FakeLLM

    llm = _FakeLLM([
        {"intent": "open_tickets", "search_query": "tickets ouverts", "equipment_id": "SAN-LAB-2000"},
        {
            "status": "answered",
            "answer": "Deux tickets fictifs sont ouverts : INC-130 et INC-125 [H1].",
            "citations": ["H1"],
            "uncertainties": [],
            "clarification_question": None,
        },
        {"intent": "create_ticket", "search_query": "alerte AL-01", "equipment_id": "SAN-LAB-2000"},
        {
            "equipment_id": "SAN-LAB-2000",
            "title": "Alerte AL-01 via MCP",
            "description": "Chemin FC dégradé sur HBA1.",
            "evidence_tags": ["E1"],
        },
    ])
    settings = Settings(
        data_dir=tmp_path / "data",
        bundled_pdf=BUNDLED_PDF,
        describe_figures=False,
        text_dimension=16,
        visual_dimension=8,
    )
    svc = MaintiDocService(settings, encoders=_FakeEncoders(16, 8), llm=llm)
    approver, _ = svc.login("approver", "approver123")
    try:
        svc.prepare()
        t1 = svc.ask("real-mcp", "Quels sont les tickets ouverts ?", principal=approver)
        assert t1["status"] == "answered"
        assert any(s["step"] == "mcp:get_open_tickets" for s in t1["trace"])

        t2 = svc.ask("real-mcp", "Crée un ticket pour AL-01", principal=approver)
        assert t2["status"] == "awaiting_approval"
        resumed = svc.resume("real-mcp", {"approved": True}, principal=approver)
        assert resumed["status"] == "ticket_created"
        assert resumed["ticket_result"]["created"] is True
        new_id = resumed["ticket_result"]["ticket"]["ticket_id"]
        open_ids = [t["ticket_id"] for t in svc.open_tickets("SAN-LAB-2000", principal=approver)["items"]]
        assert new_id in open_ids
    finally:
        svc.close()
