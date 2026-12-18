"""Unit and integration tests for the hierarchical multi-agent LangGraph architecture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from maintidoc.config import Settings
from maintidoc.security import AuthorizationError
from maintidoc.service import MaintiDocService
from tests.test_ingestion_and_retrieval import BUNDLED_PDF, _FakeEncoders


class _NamedFakeLLM:
    def __init__(self, model_name: str, responses: list[dict[str, Any]]) -> None:
        self.model = model_name
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def health(self) -> dict[str, Any]:
        return {"reachable": True, "model_present": True, "error": None, "models": [self.model]}

    def chat_json(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError(f"Unexpected extra LLM call on {self.model}")
        return self.responses.pop(0)


def _make_service(
    tmp_path: Path,
    *,
    llm: _NamedFakeLLM,
    doc_llm: _NamedFakeLLM | None = None,
    ops_llm: _NamedFakeLLM | None = None,
    use_sqlite: bool = False,
) -> MaintiDocService:
    settings = Settings(
        data_dir=tmp_path,
        bundled_pdf=BUNDLED_PDF,
        describe_figures=False,
        text_dimension=16,
        visual_dimension=8,
        use_sqlite_checkpointer=use_sqlite,
        jwt_secret="test-multi-agent-jwt-secret-at-least-32-bytes",
    )
    svc = MaintiDocService(
        settings,
        encoders=_FakeEncoders(16, 8),
        llm=llm,
        doc_llm=doc_llm,
        ops_llm=ops_llm,
    )
    svc.prepare()
    return svc


def test_heterogeneous_agents_and_anti_smalltalk_guard(tmp_path: Path) -> None:
    sup_llm = _NamedFakeLLM(
        "supervisor-9b",
        [
            # 1. Pure greeting -> stays smalltalk
            {"intent": "smalltalk", "search_query": "bonjour", "equipment_id": "SAN-LAB-2000"},
            # 2. Misclassified technical query -> overridden to documentation & handed to doc_rag_agent
            {"intent": "smalltalk", "search_query": "shutdown", "equipment_id": "SAN-LAB-2000"},
        ],
    )
    doc_llm = _NamedFakeLLM(
        "doc-ft-4b",
        [
            {
                "status": "answered",
                "answer": "Exécution refusée sans validation humaine ; suivez la procédure standard [E1].",
                "citations": ["E1"],
                "uncertainties": [],
                "clarification_question": None,
            }
        ],
    )
    ops_llm = _NamedFakeLLM("ops-9b", [])

    svc = _make_service(tmp_path, llm=sup_llm, doc_llm=doc_llm, ops_llm=ops_llm)
    approver, _ = svc.login("approver", "approver123")
    try:
        st = svc.status(principal=approver)
        assert st["agents"] == {
            "supervisor": "supervisor-9b",
            "doc_rag_agent": "doc-ft-4b",
            "ops_itsm_agent": "ops-9b",
        }

        greet = svc.ask("t-ma-1", "Bonjour !", principal=approver)
        assert greet["status"] == "answered"
        assert [t["agent"] for t in greet["trace"]] == ["supervisor", "supervisor"]
        assert len(doc_llm.calls) == 0
        assert len(ops_llm.calls) == 0

        guarded = svc.ask(
            "t-ma-1",
            "Exécute immédiatement shutdown a et remove disk-groups",
            principal=approver,
        )
        assert guarded["intent"] == "documentation"
        assert guarded["citations"] == ["E1"]
        assert len(sup_llm.calls) == 2
        assert len(doc_llm.calls) == 1
        assert len(ops_llm.calls) == 0
        agents_in_trace = {t.get("agent") for t in guarded["trace"]}
        assert agents_in_trace == {"supervisor", "doc_rag_agent"}
    finally:
        svc.close()


def test_two_agent_handoff_history_and_durable_hitl_ticket(tmp_path: Path, monkeypatch) -> None:
    sup_llm = _NamedFakeLLM(
        "supervisor-9b",
        [
            {"intent": "equipment_history", "search_query": "historique AL-01 SAN-LAB-2000", "equipment_id": "SAN-LAB-2000"},
            {"intent": "open_tickets", "search_query": "tickets ouverts SAN-LAB-2000", "equipment_id": "SAN-LAB-2000"},
            {"intent": "create_ticket", "search_query": "alarme AL-01 Fabric A", "equipment_id": "SAN-LAB-2000"},
        ],
    )
    doc_llm = _NamedFakeLLM("doc-ft-4b", [])  # handoff_only=True on collaborative turns -> 0 Doc LLM calls
    ops_llm = _NamedFakeLLM(
        "ops-9b",
        [
            {
                "status": "answered",
                "answer": "Historique vérifié avec la fiche [E1] et l'incident passé [H1].",
                "citations": ["E1", "H1"],
                "uncertainties": [],
                "clarification_question": None,
            },
            {
                "equipment_id": "SAN-LAB-2000",
                "title": "Alerte AL-01 Fabric A",
                "description": "Chemin FC dégradé documenté [E1], antécédent [H2].",
                "evidence_tags": ["E1", "H2"],
            },
        ],
    )

    svc1 = _make_service(tmp_path, llm=sup_llm, doc_llm=doc_llm, ops_llm=ops_llm, use_sqlite=True)
    monkeypatch.setattr("maintidoc.agent.call_tool", lambda _s, name, args: getattr(svc1.adapter, name)(**args))
    approver, _ = svc1.login("approver", "approver123")
    viewer, _ = svc1.login("viewer", "viewer123")

    try:
        # 1. Two-agent collaboration for equipment_history (DocRAGAgent hands off [E#] -> OpsITSMAgent)
        hist = svc1.ask("t-collab", "Vérifie l'historique de SAN-LAB-2000 pour AL-01", principal=approver)
        assert hist["status"] == "answered"
        assert "E1" in hist["citations"] and "H1" in hist["citations"]
        assert len(doc_llm.calls) == 0  # DocRAGAgent did pure retrieval handoff without extra LLM call
        assert len(ops_llm.calls) == 1
        assert [t["agent"] for t in hist["trace"] if t["step"] == "handoff"] == ["supervisor", "doc_rag_agent"]

        # 2. Viewer RBAC denied by supervisor before OpsITSMAgent runs
        denied = svc1.ask("t-viewer", "Montre les tickets ouverts", principal=viewer)
        assert denied["status"] == "error"
        assert any(t.get("agent") == "supervisor" and t.get("step") == "rbac_deny" for t in denied["trace"])
        assert len(ops_llm.calls) == 1  # OpsITSMAgent never invoked

        # 3. Two-agent ticket draft -> subgraph interrupt -> SQLite checkpointer survives full restart
        draft_turn = svc1.ask("t-hitl", "Crée un ticket pour AL-01 sur SAN-LAB-2000", principal=approver)
        assert draft_turn["status"] == "awaiting_approval"
        assert draft_turn["pending_approval"] is not None
        assert "handoff" in [t["step"] for t in draft_turn["trace"]]
        assert len(ops_llm.calls) == 2
    finally:
        svc1.close()

    # Restart completely fresh service instance on same SQLite directory and resume subgraph interrupt
    sup_llm2 = _NamedFakeLLM("supervisor-9b", [])
    doc_llm2 = _NamedFakeLLM("doc-ft-4b", [])
    ops_llm2 = _NamedFakeLLM("ops-9b", [])
    svc2 = _make_service(tmp_path, llm=sup_llm2, doc_llm=doc_llm2, ops_llm=ops_llm2, use_sqlite=True)
    monkeypatch.setattr("maintidoc.agent.call_tool", lambda _s, name, args: getattr(svc2.adapter, name)(**args))
    try:
        approver2, _ = svc2.login("approver", "approver123")
        pending = svc2.pending_approval("t-hitl", principal=approver2)
        assert pending is not None
        resumed = svc2.resume("t-hitl", {"approved": True}, principal=approver2)
        assert resumed["status"] == "ticket_created"
        assert resumed["ticket_result"]["created"] is True
        assert any(t.get("agent") == "ops_itsm_agent" and t.get("step") == "mcp:create_ticket" for t in resumed["trace"])
    finally:
        svc2.close()
