"""Unit tests for the LangGraph agent and MaintiDocService (fake LLM, no Ollama needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from maintidoc.agent import _extract_equipment_id, _sanitize_equipment_id, _sanitize_generation, _validate_generation
from maintidoc.config import Settings
from maintidoc.llm import LLMError
from maintidoc.service import MaintiDocService
from tests.test_ingestion_and_retrieval import BUNDLED_PDF, _FakeEncoders


class _FakeLLM:
    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self.model = "fake-qwen3.5"
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def health(self) -> dict[str, Any]:
        return {"reachable": True, "model_present": True, "error": None, "models": [self.model]}

    def chat_json(self, **kwargs) -> dict[str, Any]:
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("Unexpected extra LLM call.")
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _make_service(tmp_path: Path, llm: _FakeLLM) -> MaintiDocService:
    settings = Settings(
        data_dir=tmp_path / "data",
        bundled_pdf=BUNDLED_PDF,
        describe_figures=False,
        text_dimension=16,
        visual_dimension=8,
    )
    svc = MaintiDocService(settings, encoders=_FakeEncoders(16, 8), llm=llm)
    svc.prepare()
    return svc


def test_citation_validation_and_sanitization():
    issues, _ = _validate_generation(
        {"status": "answered", "answer": "AL-01 signifie chemin dégradé [E99].", "citations": ["E99"]},
        {"E1", "E2"},
    )
    assert len(issues) == 3

    sanitized = _sanitize_generation(
        {
            "status": "answered",
            "answer": "AL-01 signifie chemin dégradé [E99].",
            "citations": ["E99"],
            "uncertainties": [],
            "clarification_question": None,
        },
        {"E1", "E2"},
    )
    # Invalid tag stripped -> no valid citation left -> status downgraded for safety
    assert "[E99]" not in sanitized["answer"]
    assert sanitized["citations"] == []
    assert sanitized["status"] == "insufficient_evidence"

    # Answered status clears any stray clarification_question
    answered = _sanitize_generation(
        {
            "status": "answered",
            "answer": "Non, le voyant orange seul ne suffit pas [E1].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": "Quel code ?",
        },
        {"E1"},
    )
    assert answered["clarification_question"] is None

    # Procedure / document references must never hijack equipment_id
    assert _extract_equipment_id("Vérifier DIAG-FC-01 et PROC-SAN-01 sur SAN-MAN-001", "SAN-LAB-2000") == "SAN-LAB-2000"
    assert _sanitize_equipment_id("DIAG-FC-01", "SAN-LAB-2000") == "SAN-LAB-2000"
    assert _extract_equipment_id("Alerte sur SAN-PROD-42", "SAN-LAB-2000") == "SAN-PROD-42"


def test_agent_documentation_repair_and_followup_memory(tmp_path):
    llm = _FakeLLM([
        # Turn 1 analyze: clarification scenario
        {"intent": "documentation", "search_query": "voyant orange cause", "equipment_id": "SAN-LAB-2000"},
        # Turn 1 generate: first tries invalid citation E99 -> triggers 1 repair call
        {
            "status": "needs_clarification",
            "answer": "Un voyant orange seul ne suffit pas [E99].",
            "citations": ["E99"],
            "uncertainties": [],
            "clarification_question": "Quel est le code d'alarme, le modèle et le contexte du panneau ?",
        },
        # Turn 1 repair: valid citation E1
        {
            "status": "needs_clarification",
            "answer": "Un voyant orange seul ne suffit pas [E1].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": "Quel est le code d'alarme, le modèle et le contexte du panneau ?",
        },
        # Turn 2 analyze: user replies just "AL-01" -> router sees history and rewrites
        {"intent": "documentation", "search_query": "Signification alarme AL-01 voyant orange", "equipment_id": "SAN-LAB-2000"},
        # Turn 2 generate: grounded answer
        {
            "status": "answered",
            "answer": "AL-01 correspond à un chemin FC dégradé [E1].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": None,
        },
    ])
    svc = _make_service(tmp_path, llm)
    approver, _ = svc.login("approver", "approver123")
    try:
        t1 = svc.ask("t1", "Le voyant orange est allumé : quelle est la cause ?", principal=approver)
        assert t1["status"] == "needs_clarification"
        assert t1["citations"] == ["E1"]
        assert any("réparation" in s["detail"].lower() for s in t1["trace"])

        t2 = svc.ask("t1", "AL-01", principal=approver)
        assert t2["status"] == "answered"
        assert "AL-01" in t2["answer"]
        # Confirm conversation history was sent to the Turn 2 router prompt
        turn2_router_prompt = llm.calls[3]["user"]
        assert "voyant orange" in turn2_router_prompt.lower()
    finally:
        svc.close()


def test_agent_extractive_fallback_when_ollama_unreachable(tmp_path):
    llm = _FakeLLM([
        LLMError("Connection refused"),  # analyze fallback
        LLMError("Connection refused"),  # generate fallback
    ])
    svc = _make_service(tmp_path, llm)
    viewer, _ = svc.login("viewer", "viewer123")
    try:
        res = svc.ask("t-offline", "Quel est le sens de AL-01 ?", principal=viewer)
        assert res["status"] == "insufficient_evidence"
        assert "indisponible" in res["answer"].lower()
        assert res["evidence_pack"]
        assert any("Fallback extractif" in s["detail"] for s in res["trace"])
    finally:
        svc.close()


def test_agent_mcp_history_and_hitl_ticket_approval_and_rejection(tmp_path, monkeypatch):
    """Uses in-process adapter directly via monkeypatched call_tool so it runs in sandbox too."""
    llm = _FakeLLM([
        # Turn 1: history read
        {"intent": "equipment_history", "search_query": "historique SAN-LAB-2000", "equipment_id": "SAN-LAB-2000"},
        {
            "status": "answered",
            "answer": "Quatre interventions fictives sont enregistrées (INC-104 à INC-130) [H1].",
            "citations": ["H1"],
            "uncertainties": [],
            "clarification_question": None,
        },
        # Turn 2: create ticket -> draft -> interrupt -> approve
        {"intent": "create_ticket", "search_query": "alerte AL-01 Fabric A", "equipment_id": "SAN-LAB-2000"},
        {
            "equipment_id": "SAN-LAB-2000",
            "title": "Alerte AL-01 sur Fabric A",
            "description": "Chemin FC dégradé sur HBA1, vérifier DIAG-FC-01.",
            "evidence_tags": ["E1"],
        },
        # Turn 3: create ticket -> interrupt -> reject
        {"intent": "create_ticket", "search_query": "alerte AL-04 capacité", "equipment_id": "SAN-LAB-2000"},
        {
            "equipment_id": "SAN-LAB-2000",
            "title": "Alerte AL-04 capacité faible",
            "description": "Volume VOL-DB proche saturation.",
            "evidence_tags": ["E1"],
        },
    ])
    svc = _make_service(tmp_path, llm)

    # Route MCP calls synchronously to adapter (real MCP transport is covered by test_maintenance_mcp.py)
    def _direct_call(_server, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return getattr(svc.adapter, tool_name)(**arguments)

    monkeypatch.setattr("maintidoc.agent.call_tool", _direct_call)
    approver, _ = svc.login("approver", "approver123")

    try:
        # 1. History read
        hist = svc.ask("t-mcp", "Historique de SAN-LAB-2000 ?", principal=approver)
        assert hist["status"] == "answered"
        assert "H1" in hist["citations"]
        assert any(s["step"] == "mcp:get_equipment_history" for s in hist["trace"])

        # 2. Ticket draft -> interrupt -> no ticket created yet -> approve -> created
        before_count = len(svc.adapter.get_open_tickets("SAN-LAB-2000")["items"])
        draft_turn = svc.ask("t-mcp", "Crée un ticket pour AL-01", principal=approver)
        assert draft_turn["status"] == "awaiting_approval"
        assert svc.pending_approval("t-mcp", principal=approver) is not None
        assert len(svc.adapter.get_open_tickets("SAN-LAB-2000")["items"]) == before_count

        created = svc.resume("t-mcp", {"approved": True}, principal=approver)
        assert created["status"] == "ticket_created"
        assert created["ticket_result"]["created"] is True
        assert "approver (approver)" in created["answer"]
        assert svc.pending_approval("t-mcp", principal=approver) is None
        assert len(svc.adapter.get_open_tickets("SAN-LAB-2000")["items"]) == before_count + 1

        # 3. Ticket draft -> reject -> no new ticket created
        draft2 = svc.ask("t-mcp", "Crée un ticket pour AL-04", principal=approver)
        assert draft2["status"] == "awaiting_approval"
        rejected = svc.resume("t-mcp", {"approved": False}, principal=approver)
        assert rejected["status"] == "ticket_rejected"
        assert svc.pending_approval("t-mcp", principal=approver) is None
        assert len(svc.adapter.get_open_tickets("SAN-LAB-2000")["items"]) == before_count + 1
    finally:
        svc.close()


def test_new_message_supersedes_pending_approval(tmp_path, monkeypatch):
    llm = _FakeLLM([
        # Turn 1: create ticket -> enters interrupt
        {"intent": "create_ticket", "search_query": "alerte AL-02", "equipment_id": "SAN-LAB-2000"},
        {
            "equipment_id": "SAN-LAB-2000",
            "title": "Alerte AL-02 disque",
            "description": "Disque en pré-alerte.",
            "evidence_tags": ["E1"],
        },
        # Turn 2: user sends a new question instead of approving -> supersedes cleanly
        {"intent": "documentation", "search_query": "MPIO definition", "equipment_id": "SAN-LAB-2000"},
        {
            "status": "answered",
            "answer": "MPIO gère les chemins multiples et le basculement [E1].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": None,
        },
    ])
    svc = _make_service(tmp_path, llm)
    approver, _ = svc.login("approver", "approver123")
    monkeypatch.setattr(
        "maintidoc.agent.call_tool",
        lambda _s, name, args: getattr(svc.adapter, name)(**args),
    )
    try:
        before = len(svc.adapter.get_open_tickets("SAN-LAB-2000")["items"])
        t1 = svc.ask("t-sup", "Prépare un ticket pour AL-02", principal=approver)
        assert t1["status"] == "awaiting_approval"
        assert svc.pending_approval("t-sup", principal=approver) is not None

        t2 = svc.ask("t-sup", "Finalement, que signifie MPIO ?", principal=approver)
        assert t2["status"] == "answered"
        assert svc.pending_approval("t-sup", principal=approver) is None
        assert len(svc.adapter.get_open_tickets("SAN-LAB-2000")["items"]) == before
    finally:
        svc.close()
