"""Fictional local maintenance adapter; it is not connected to an external system."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


SOURCE = "local_test_adapter"
_EQUIPMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@runtime_checkable
class MaintenanceAdapter(Protocol):
    """Contract shared by LocalMaintenanceAdapter (SQLite) and GlpiMaintenanceAdapter (GLPI 10)."""

    source_name: str
    real_system_connected: bool

    def get_equipment_history(self, equipment_id: str) -> dict[str, Any]: ...

    def get_open_tickets(self, equipment_id: str = "") -> dict[str, Any]: ...

    def approve_draft(
        self,
        *,
        equipment_id: str,
        title: str,
        description: str,
        idempotency_key: str,
        approved_by: str = "human_ui",
    ) -> str: ...

    def create_ticket(
        self,
        *,
        equipment_id: str,
        title: str,
        description: str,
        idempotency_key: str,
        approval_token: str,
    ) -> dict[str, Any]: ...


def validate_equipment_id(value: str) -> str:
    value = value.strip()
    if not _EQUIPMENT_ID.fullmatch(value):
        raise ValueError("equipment_id is required and must be 1–64 simple identifier characters.")
    return value.upper()


def validate_ticket_draft(equipment_id: str, title: str, description: str, idempotency_key: str) -> dict[str, str]:
    equipment_id = validate_equipment_id(equipment_id)
    title = title.strip()
    description = description.strip()
    idempotency_key = idempotency_key.strip()
    if not title or len(title) > 120:
        raise ValueError("title must contain 1–120 characters.")
    if not description or len(description) > 4000:
        raise ValueError("description must contain 1–4000 characters.")
    if not idempotency_key or len(idempotency_key) > 128:
        raise ValueError("idempotency_key must contain 1–128 characters.")
    return {
        "equipment_id": equipment_id,
        "title": title,
        "description": description,
        "idempotency_key": idempotency_key,
    }


def draft_sha256(draft: dict[str, str]) -> str:
    packed = json.dumps(draft, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def suggest_maintenance_tool(question: str) -> str:
    """Keyword fallback used only when the LLM router is unavailable."""
    q = question.casefold()
    if any(term in q for term in ("historique", "history", "antécédent", "antecedent", "interventions passées", "past interventions")):
        return "get_equipment_history"
    if any(term in q for term in ("tickets ouverts", "ticket ouvert", "open tickets", "open ticket")):
        return "get_open_tickets"
    if any(term in q for term in ("create a ticket", "créer un ticket", "creer un ticket", "ouvrir un ticket", "prepare a ticket", "préparer un ticket", "preparer un ticket")):
        return "ticket_draft"
    return "none"


class ApprovalRequired(PermissionError):
    """Raised when ticket creation has no matching human-approved draft."""


class LocalMaintenanceAdapter:
    """SQLite-backed training adapter with synthetic equipment and ticket data."""

    source_name: str = SOURCE
    real_system_connected: bool = False

    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS equipment_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    equipment_id TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    event TEXT NOT NULL,
                    source TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS approvals (
                    token_hash TEXT PRIMARY KEY,
                    draft_hash TEXT NOT NULL,
                    approved_by TEXT NOT NULL,
                    approved_at TEXT NOT NULL,
                    consumed_at TEXT
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    occurred_at TEXT NOT NULL,
                    action TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    equipment_id TEXT,
                    reference_id TEXT,
                    detail TEXT NOT NULL
                );
                """
            )
            if db.execute("SELECT COUNT(*) FROM equipment_history").fetchone()[0] == 0:
                # Synthetic history covering both the legacy SAN-LAB-2000 training manual and Dell PowerVault ME5 assets.
                db.executemany(
                    "INSERT INTO equipment_history(equipment_id,occurred_at,event,source) VALUES(?,?,?,?)",
                    [
                        ("SAN-LAB-2000", "2026-09-18T09:30:00+00:00", "INC-104 · Fabric A · Perte temporaire de chemin HBA1 ; surveillance.", SOURCE),
                        ("SAN-LAB-2000", "2026-10-02T14:10:00+00:00", "INC-117 · Disque B03 · Pré-alerte ; examen du groupe de protection.", SOURCE),
                        ("SAN-LAB-2000", "2026-10-20T08:45:00+00:00", "INC-125 · Volume VOL-DB · Capacité à 88 % ; analyse de tendance.", SOURCE),
                        ("SAN-LAB-2000", "2026-10-25T16:20:00+00:00", "INC-130 · Contrôleur B · Événement non reproductible ; suivi.", SOURCE),
                        ("ME5024-01", "2026-11-12T11:05:00+00:00", "Événement 55 · Disque SFF logement 7 · Alerte SMART ; vérification FTOL effectuée.", SOURCE),
                        ("ME5024-01", "2026-11-28T08:15:00+00:00", "Événement 551 · PCM 1 · Perte d'alimentation CA vérifiée ; câble réenclenché.", SOURCE),
                        ("ME5084-01", "2026-12-01T15:40:00+00:00", "Événement 609 · Tiroir 0 · Alerte ouverture prolongée ; tiroir refermé et verrouillé.", SOURCE),
                    ],
                )
            if db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0:
                db.executemany(
                    "INSERT INTO tickets VALUES(?,?,?,?,?,?,?,?)",
                    [
                        ("INC-104", "fixture-inc-104", "SAN-LAB-2000", "Perte temporaire de chemin HBA1 (Fabric A)", "Ticket fictif issu du manuel.", "closed", "2026-09-18T09:35:00+00:00", SOURCE),
                        ("INC-117", "fixture-inc-117", "SAN-LAB-2000", "Pré-alerte disque B03", "Ticket fictif issu du manuel.", "closed", "2026-10-02T14:15:00+00:00", SOURCE),
                        ("INC-125", "fixture-inc-125", "SAN-LAB-2000", "Capacité VOL-DB à 88 % — analyse de tendance", "Ticket fictif issu du manuel.", "open", "2026-10-20T08:50:00+00:00", SOURCE),
                        ("INC-130", "fixture-inc-130", "SAN-LAB-2000", "Contrôleur B — événement non reproductible", "Ticket fictif issu du manuel.", "open", "2026-10-25T16:25:00+00:00", SOURCE),
                        ("ME5-OPEN-01", "fixture-me5-01", "ME5024-01", "Événement 55 SMART sur disque logement 7", "Ticket local fictif pour démonstration Dell ME5.", "open", "2026-11-12T11:10:00+00:00", SOURCE),
                    ],
                )

    @staticmethod
    def _equipment_id(value: str) -> str:
        return validate_equipment_id(value)

    @staticmethod
    def _validate_draft(equipment_id: str, title: str, description: str, idempotency_key: str) -> dict[str, str]:
        return validate_ticket_draft(equipment_id, title, description, idempotency_key)

    @staticmethod
    def _draft_hash(draft: dict[str, str]) -> str:
        return draft_sha256(draft)

    def _audit(self, action: str, outcome: str, equipment_id: str | None = None,
               reference_id: str | None = None, detail: str = "") -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO audit_log(occurred_at,action,outcome,equipment_id,reference_id,detail) VALUES(?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), action, outcome,
                 equipment_id, reference_id, detail[:300]),
            )

    def get_equipment_history(self, equipment_id: str) -> dict[str, Any]:
        equipment_id = self._equipment_id(equipment_id)
        try:
            with self._connect() as db:
                records = db.execute(
                    "SELECT occurred_at,event,source FROM equipment_history WHERE equipment_id=? ORDER BY occurred_at DESC",
                    (equipment_id,),
                ).fetchall()
            result = {"source": SOURCE, "real_system_connected": False,
                      "equipment_id": equipment_id, "items": [dict(row) for row in records]}
            self._audit("get_equipment_history", "success", equipment_id,
                        detail=f"returned={len(records)}")
            return result
        except Exception as exc:
            self._audit("get_equipment_history", "error", equipment_id,
                        detail=type(exc).__name__)
            raise

    def get_open_tickets(self, equipment_id: str = "") -> dict[str, Any]:
        equipment_id = self._equipment_id(equipment_id) if equipment_id.strip() else ""
        try:
            with self._connect() as db:
                if equipment_id:
                    records = db.execute(
                        "SELECT ticket_id,equipment_id,title,status,created_at,source FROM tickets WHERE status='open' AND equipment_id=? ORDER BY created_at DESC",
                        (equipment_id,),
                    ).fetchall()
                else:
                    records = db.execute(
                        "SELECT ticket_id,equipment_id,title,status,created_at,source FROM tickets WHERE status='open' ORDER BY created_at DESC"
                    ).fetchall()
            result = {"source": SOURCE, "real_system_connected": False,
                      "items": [dict(row) for row in records]}
            self._audit("get_open_tickets", "success", equipment_id or None,
                        detail=f"returned={len(records)}")
            return result
        except Exception as exc:
            self._audit("get_open_tickets", "error", equipment_id or None,
                        detail=type(exc).__name__)
            raise

    def approve_draft(self, *, equipment_id: str, title: str, description: str,
                      idempotency_key: str, approved_by: str = "human_ui") -> str:
        """Issue a one-time approval token; deliberately not exposed as an MCP tool."""
        draft = self._validate_draft(equipment_id, title, description, idempotency_key)
        approved_by = approved_by.strip()[:80]
        if not approved_by:
            raise ValueError("approved_by is required.")
        with self._connect() as db:
            known_equipment = db.execute(
                "SELECT 1 FROM equipment_history WHERE equipment_id=? LIMIT 1",
                (draft["equipment_id"],),
            ).fetchone()
        if not known_equipment:
            raise ValueError("Ticket drafts require an equipment ID known to the local test adapter.")
        token = secrets.token_urlsafe(32)
        with self._connect() as db:
            db.execute(
                "INSERT INTO approvals(token_hash,draft_hash,approved_by,approved_at) VALUES(?,?,?,?)",
                (hashlib.sha256(token.encode()).hexdigest(), self._draft_hash(draft),
                 approved_by, datetime.now(timezone.utc).isoformat()),
            )
        self._audit("human_approval", "approved", draft["equipment_id"],
                    detail=f"approved_by={approved_by}")
        return token

    def create_ticket(self, *, equipment_id: str, title: str, description: str,
                      idempotency_key: str, approval_token: str) -> dict[str, Any]:
        draft = self._validate_draft(equipment_id, title, description, idempotency_key)
        equipment_id = draft["equipment_id"]
        draft_hash = self._draft_hash(draft)
        if not approval_token or len(approval_token) > 256:
            self._audit("create_ticket", "rejected", equipment_id,
                        detail="human approval token missing")
            raise ApprovalRequired("Human approval is required before ticket creation.")
        token_hash = hashlib.sha256(approval_token.encode()).hexdigest()
        try:
            with self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                existing = db.execute(
                    "SELECT * FROM tickets WHERE idempotency_key=?", (draft["idempotency_key"],)
                ).fetchone()
                if existing:
                    if self._draft_hash({
                        "equipment_id": existing["equipment_id"],
                        "title": existing["title"],
                        "description": existing["description"],
                        "idempotency_key": existing["idempotency_key"],
                    }) != draft_hash:
                        raise ValueError("idempotency_key was already used for a different ticket draft.")
                    result = self._ticket_result(existing, created=False)
                    db.commit()
                    self._audit("create_ticket", "idempotent_replay", equipment_id,
                                result["ticket"]["ticket_id"], detail="existing ticket returned")
                    return result

                approval = db.execute(
                    "SELECT * FROM approvals WHERE token_hash=? AND draft_hash=? AND consumed_at IS NULL",
                    (token_hash, draft_hash),
                ).fetchone()
                if not approval:
                    raise ApprovalRequired("A matching, unused human approval is required before ticket creation.")
                ticket_id = f"LOCAL-{uuid.uuid4().hex[:12].upper()}"
                created_at = datetime.now(timezone.utc).isoformat()
                db.execute(
                    "INSERT INTO tickets VALUES(?,?,?,?,?,?,?,?)",
                    (ticket_id, draft["idempotency_key"], equipment_id, draft["title"],
                     draft["description"], "open", created_at, SOURCE),
                )
                db.execute(
                    "UPDATE approvals SET consumed_at=? WHERE token_hash=?",
                    (created_at, token_hash),
                )
                row = db.execute("SELECT * FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
                db.commit()
            result = self._ticket_result(row, created=True)
            self._audit("create_ticket", "success", equipment_id, ticket_id,
                        detail="local test ticket created after approval")
            return result
        except Exception as exc:
            self._audit("create_ticket", "error", equipment_id,
                        detail=type(exc).__name__)
            raise

    @staticmethod
    def _ticket_result(row: sqlite3.Row, *, created: bool) -> dict[str, Any]:
        return {
            "source": SOURCE,
            "real_system_connected": False,
            "created": created,
            "ticket": {
                "ticket_id": row["ticket_id"], "equipment_id": row["equipment_id"],
                "title": row["title"], "status": row["status"],
                "created_at": row["created_at"],
            },
        }

