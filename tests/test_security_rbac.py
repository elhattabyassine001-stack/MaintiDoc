"""Milestone 5 security tests: local Argon2id auth, JWT verification, RBAC matrix & thread isolation."""

from __future__ import annotations

import pytest

from maintidoc.config import Settings
from maintidoc.security import (
    AuthStore,
    AuthenticationError,
    AuthorizationError,
    redact_secrets,
)
from maintidoc.service import MaintiDocService
from tests.test_agent_and_service import _FakeLLM
from tests.test_ingestion_and_retrieval import BUNDLED_PDF, _FakeEncoders


def test_argon2_auth_jwt_expiry_tampering_and_revocation(tmp_path):
    store = AuthStore(tmp_path / "auth.sqlite3", jwt_secret="S" * 40, jwt_ttl_seconds=3600)
    created = store.create_user(username="alice", password="strong-password", role="approver", groups=["public", "san-ops"])
    assert created.role == "approver"
    assert created.groups == ("public", "san-ops")

    # Wrong password rejected
    with pytest.raises(AuthenticationError):
        store.authenticate("alice", "wrong-password")

    # Valid login issues verifiable JWT
    principal, token = store.authenticate("alice", "strong-password")
    verified = store.verify_token(token)
    assert verified == principal

    # Tampered JWT rejected
    with pytest.raises(AuthenticationError):
        store.verify_token(token[:-4] + "XXXX")

    # Expired JWT rejected
    expired_token = store.issue_token(principal, ttl_seconds=-5)
    with pytest.raises(AuthenticationError, match="expirée"):
        store.verify_token(expired_token)

    # Deactivating account immediately revokes existing valid tokens
    store.set_active("alice", False)
    with pytest.raises(AuthenticationError):
        store.verify_token(token)


def test_secret_redaction_strips_jwts_and_tokens():
    sample = "Error with bearer=secret123 and eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c3JfMSJ9.abc123def456 approval_token=tok999"
    redacted = redact_secrets(sample)
    assert "secret123" not in redacted
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
    assert "tok999" not in redacted
    assert "[REDACTED_JWT]" in redacted


def test_rbac_matrix_and_verified_approver_identity(tmp_path, monkeypatch):
    llm = _FakeLLM([
        # 1. viewer tries MCP history -> blocked before MCP call
        {"intent": "equipment_history", "search_query": "historique", "equipment_id": "SAN-LAB-2000"},
        # 2. viewer tries create_ticket -> blocked before MCP/draft
        {"intent": "create_ticket", "search_query": "ticket AL-01", "equipment_id": "SAN-LAB-2000"},
        # 3. tech drafts ticket -> allowed to draft, DENIED on approve!
        {"intent": "create_ticket", "search_query": "alerte AL-01", "equipment_id": "SAN-LAB-2000"},
        {
            "equipment_id": "SAN-LAB-2000",
            "title": "Alerte AL-01 Fabric A",
            "description": "Chemin FC dégradé.",
            "evidence_tags": ["E1"],
        },
        # 4. approver drafts & approves -> verified identity ignores spoofed approved_by
        {"intent": "create_ticket", "search_query": "alerte AL-02", "equipment_id": "SAN-LAB-2000"},
        {
            "equipment_id": "SAN-LAB-2000",
            "title": "Alerte AL-02 Disque B03",
            "description": "Pré-alerte disque.",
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
    monkeypatch.setattr(
        "maintidoc.agent.call_tool",
        lambda _s, name, args: getattr(svc.adapter, name)(**args),
    )
    try:
        svc.prepare()
        viewer, _ = svc.login("viewer", "viewer123")
        tech, _ = svc.login("tech", "tech123")
        approver, _ = svc.login("approver", "approver123")

        # Viewer blocked from direct MCP open_tickets and admin doc ops
        with pytest.raises(AuthorizationError):
            svc.open_tickets(principal=viewer)
        with pytest.raises(AuthorizationError):
            svc.delete_document(svc.default_document_id, principal=viewer)
        with pytest.raises(AuthorizationError):
            svc.delete_document(svc.default_document_id, principal=tech)
        with pytest.raises(AuthorizationError):
            svc.delete_document(svc.default_document_id, principal=approver)

        # Viewer blocked by agent RBAC gate on MCP/ticket intents
        v_hist = svc.ask("v-thread", "Montre l'historique SAN-LAB-2000", principal=viewer)
        assert v_hist["status"] == "error"
        assert any(s["step"] == "rbac_deny" for s in v_hist["trace"])
        assert not any(s["step"].startswith("mcp:") for s in v_hist["trace"])

        v_tkt = svc.ask("v-thread", "Crée un ticket pour AL-01", principal=viewer)
        assert v_tkt["status"] == "error"
        assert svc.pending_approval("v-thread", principal=viewer) is None

        # Technician can draft ticket, but CANNOT approve it
        before = len(svc.adapter.get_open_tickets("SAN-LAB-2000")["items"])
        t_draft = svc.ask("tech-thread", "Prépare un ticket AL-01", principal=tech)
        assert t_draft["status"] == "awaiting_approval"
        assert t_draft["pending_approval"]["can_approve"] is False
        with pytest.raises(AuthorizationError):
            svc.resume("tech-thread", {"approved": True}, principal=tech)
        assert len(svc.adapter.get_open_tickets("SAN-LAB-2000")["items"]) == before

        # Cross-user thread isolation: even approver cannot hijack tech's thread
        with pytest.raises(AuthorizationError):
            svc.pending_approval("tech-thread", principal=approver)
        with pytest.raises(AuthorizationError):
            svc.resume("tech-thread", {"approved": True}, principal=approver)
        with pytest.raises(AuthorizationError):
            svc.ask("tech-thread", "Question intruse", principal=approver)

        # Approver approves own draft -> verified Principal overrides any spoofed approved_by
        a_draft = svc.ask("app-thread", "Prépare un ticket AL-02", principal=approver)
        assert a_draft["status"] == "awaiting_approval"
        assert a_draft["pending_approval"]["can_approve"] is True
        res = svc.resume(
            "app-thread",
            {"approved": True, "approved_by": "spoofed_ceo"},
            principal=approver,
        )
        assert res["status"] == "ticket_created"
        assert "spoofed_ceo" not in res["answer"]
        assert "approver (approver)" in res["answer"]
    finally:
        svc.close()
