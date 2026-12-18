"""GLPI 10 REST API maintenance adapter with local HITL approval, idempotency, and audit boundary.

MaintiDoc keeps approval tokens, idempotency keys, and audit logs on its own SQLite side
while reading assets/tickets from GLPI 10 (`/apirest.php`) and creating GLPI Tickets only
after verifying a matching, unused human approval token.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .config import Settings
from .maintenance import (
    ApprovalRequired,
    LocalMaintenanceAdapter,
    MaintenanceAdapter,
    draft_sha256,
    validate_equipment_id,
    validate_ticket_draft,
)

GLPI_SOURCE = "glpi"
# GLPI Ticket statuses: 1=New, 2=Processing(assigned), 3=Processing(planned), 4=Pending, 5=Solved, 6=Closed
_OPEN_STATUSES = {1, 2, 3, 4}
_ASSET_ITEMTYPES = ("Computer", "NetworkEquipment", "Peripheral")


class GlpiError(RuntimeError):
    """Raised when the GLPI 10 REST API returns an unexpected error."""


class GlpiMaintenanceAdapter:
    """Real GLPI 10 REST API adapter behind the MaintenanceAdapter Protocol."""

    source_name: str = GLPI_SOURCE
    real_system_connected: bool = True

    def __init__(
        self,
        *,
        base_url: str,
        app_token: str,
        user_token: str,
        state_db: str | Path,
        verify_ssl: bool = True,
        timeout_s: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned:
            raise ValueError("GLPI_URL is required for the GLPI backend.")
        if not cleaned.endswith("/apirest.php"):
            cleaned = f"{cleaned}/apirest.php"
        if not app_token.strip() or not user_token.strip():
            raise ValueError("GLPI_APP_TOKEN and GLPI_USER_TOKEN are required for the GLPI backend.")

        self.api_url = cleaned
        self._app_token = app_token.strip()
        self._user_token = user_token.strip()
        self._session_token: str | None = None
        self._owns_client = client is None
        self._client = client or httpx.Client(verify=verify_ssl, timeout=timeout_s)
        self._asset_cache: dict[str, tuple[str, int]] = {}

        self.database_path = Path(state_db)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_state_db()

    # ------------------------------------------------------------ local state DB
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize_state_db(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS glpi_approvals (
                    token_hash TEXT PRIMARY KEY,
                    draft_hash TEXT NOT NULL,
                    approved_by TEXT NOT NULL,
                    approved_at TEXT NOT NULL,
                    consumed_at TEXT
                );
                CREATE TABLE IF NOT EXISTS glpi_idempotency (
                    idempotency_key TEXT PRIMARY KEY,
                    draft_hash TEXT NOT NULL,
                    ticket_id TEXT NOT NULL,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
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

    def _audit(
        self,
        action: str,
        outcome: str,
        equipment_id: str | None = None,
        reference_id: str | None = None,
        detail: str = "",
    ) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO audit_log(occurred_at,action,outcome,equipment_id,reference_id,detail) VALUES(?,?,?,?,?,?)",
                (
                    datetime.now(timezone.utc).isoformat(),
                    action,
                    outcome,
                    equipment_id,
                    reference_id,
                    detail[:300],
                ),
            )

    # ------------------------------------------------------------ GLPI session
    def _init_session(self) -> str:
        resp = self._client.get(
            f"{self.api_url}/initSession",
            headers={
                "App-Token": self._app_token,
                "Authorization": f"user_token {self._user_token}",
            },
        )
        if resp.status_code >= 400:
            raise GlpiError(f"GLPI initSession failed ({resp.status_code}): {resp.text[:240]}")
        data = resp.json()
        token = str(data.get("session_token") or "").strip()
        if not token:
            raise GlpiError("GLPI initSession returned no session_token.")
        self._session_token = token
        return token

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        retry_auth: bool = True,
    ) -> Any:
        if not self._session_token:
            self._init_session()
        headers = {
            "App-Token": self._app_token,
            "Session-Token": self._session_token or "",
        }
        url = f"{self.api_url}/{path.lstrip('/')}"
        resp = self._client.request(method, url, headers=headers, params=params, json=json_body)
        if resp.status_code == 401 and retry_auth:
            self._session_token = None
            self._init_session()
            return self._request(method, path, params=params, json_body=json_body, retry_auth=False)
        if resp.status_code >= 400:
            raise GlpiError(f"GLPI {method} {path} failed ({resp.status_code}): {resp.text[:240]}")
        if not resp.content:
            return None
        return resp.json()

    def _resolve_asset(self, equipment_id: str) -> tuple[str, int] | None:
        key = equipment_id.upper()
        if key in self._asset_cache:
            return self._asset_cache[key]
        for itemtype in _ASSET_ITEMTYPES:
            try:
                data = self._request(
                    "GET",
                    f"/search/{itemtype}",
                    params={
                        "criteria[0][field]": "1",
                        "criteria[0][searchtype]": "equals",
                        "criteria[0][value]": key,
                        "forcedisplay[0]": "1",
                        "forcedisplay[1]": "2",
                    },
                )
            except GlpiError:
                continue
            rows = (data or {}).get("data") or []
            for row in rows:
                name = str(row.get("1") or "").strip().upper()
                raw_id = row.get("2")
                if name == key and raw_id is not None:
                    resolved = (itemtype, int(raw_id))
                    self._asset_cache[key] = resolved
                    return resolved
        return None

    def _fetch_tickets(self, equipment_id: str = "", *, only_open: bool = False) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "forcedisplay[0]": "2",   # id
            "forcedisplay[1]": "1",   # name/title
            "forcedisplay[2]": "12",  # status
            "forcedisplay[3]": "15",  # date
            "forcedisplay[4]": "21",  # content
            "range": "0-49",
            "sort": "15",
            "order": "DESC",
        }
        crit_idx = 0
        if only_open:
            params[f"criteria[{crit_idx}][field]"] = "12"
            params[f"criteria[{crit_idx}][searchtype]"] = "equals"
            params[f"criteria[{crit_idx}][value]"] = "notold"
            crit_idx += 1
        if equipment_id:
            if crit_idx > 0:
                params[f"criteria[{crit_idx}][link]"] = "AND"
            # Field 1 (name) or content contains equipment_id, or linked via item name
            params[f"criteria[{crit_idx}][field]"] = "view"
            params[f"criteria[{crit_idx}][searchtype]"] = "contains"
            params[f"criteria[{crit_idx}][value]"] = equipment_id

        data = self._request("GET", "/search/Ticket", params=params)
        rows = (data or {}).get("data") or []
        results: list[dict[str, Any]] = []
        for row in rows:
            tid = row.get("2")
            if tid is None:
                continue
            status_code = int(row.get("12") or 1)
            if only_open and status_code not in _OPEN_STATUSES:
                continue
            title = str(row.get("1") or "").strip() or f"Ticket GLPI #{tid}"
            created_at = str(row.get("15") or datetime.now(timezone.utc).isoformat())
            results.append({
                "ticket_id": f"GLPI-{tid}",
                "equipment_id": equipment_id or self._infer_equipment(title, str(row.get("21") or "")),
                "title": title,
                "status": "open" if status_code in _OPEN_STATUSES else "closed",
                "created_at": created_at,
                "source": GLPI_SOURCE,
            })
        return results

    @staticmethod
    def _infer_equipment(title: str, content: str) -> str:
        import re
        match = re.search(r"\b([A-Z]{2,8}[0-9]{0,4}-[A-Z0-9]{2,8}(?:-\d{1,6})?)\b", f"{title} {content}")
        return match.group(1) if match else "GLPI-ASSET"

    # ------------------------------------------------------------ MaintenanceAdapter API
    def get_equipment_history(self, equipment_id: str) -> dict[str, Any]:
        equipment_id = validate_equipment_id(equipment_id)
        try:
            tickets = self._fetch_tickets(equipment_id, only_open=False)
            items = [
                {
                    "occurred_at": t["created_at"],
                    "event": f"{t['ticket_id']} ({t['status']}) · {t['title']}",
                    "source": GLPI_SOURCE,
                }
                for t in tickets
            ]
            result = {
                "source": GLPI_SOURCE,
                "real_system_connected": True,
                "equipment_id": equipment_id,
                "items": items,
            }
            self._audit("get_equipment_history", "success", equipment_id, detail=f"glpi returned={len(items)}")
            return result
        except Exception as exc:
            self._audit("get_equipment_history", "error", equipment_id, detail=type(exc).__name__)
            raise

    def get_open_tickets(self, equipment_id: str = "") -> dict[str, Any]:
        equipment_id = validate_equipment_id(equipment_id) if equipment_id.strip() else ""
        try:
            items = self._fetch_tickets(equipment_id, only_open=True)
            result = {
                "source": GLPI_SOURCE,
                "real_system_connected": True,
                "items": items,
            }
            self._audit("get_open_tickets", "success", equipment_id or None, detail=f"glpi returned={len(items)}")
            return result
        except Exception as exc:
            self._audit("get_open_tickets", "error", equipment_id or None, detail=type(exc).__name__)
            raise

    def approve_draft(
        self,
        *,
        equipment_id: str,
        title: str,
        description: str,
        idempotency_key: str,
        approved_by: str = "human_ui",
    ) -> str:
        draft = validate_ticket_draft(equipment_id, title, description, idempotency_key)
        approved_by = approved_by.strip()[:80]
        if not approved_by:
            raise ValueError("approved_by is required.")
        token = secrets.token_urlsafe(32)
        with self._connect() as db:
            db.execute(
                "INSERT INTO glpi_approvals(token_hash,draft_hash,approved_by,approved_at) VALUES(?,?,?,?)",
                (
                    hashlib.sha256(token.encode()).hexdigest(),
                    draft_sha256(draft),
                    approved_by,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        self._audit("human_approval", "approved", draft["equipment_id"], detail=f"glpi approved_by={approved_by}")
        return token

    def create_ticket(
        self,
        *,
        equipment_id: str,
        title: str,
        description: str,
        idempotency_key: str,
        approval_token: str,
    ) -> dict[str, Any]:
        draft = validate_ticket_draft(equipment_id, title, description, idempotency_key)
        equipment_id = draft["equipment_id"]
        d_hash = draft_sha256(draft)
        if not approval_token or len(approval_token) > 256:
            self._audit("create_ticket", "rejected", equipment_id, detail="glpi human approval token missing")
            raise ApprovalRequired("Human approval is required before ticket creation.")
        token_hash = hashlib.sha256(approval_token.encode()).hexdigest()

        try:
            with self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                existing = db.execute(
                    "SELECT * FROM glpi_idempotency WHERE idempotency_key=?",
                    (draft["idempotency_key"],),
                ).fetchone()
                if existing:
                    if existing["draft_hash"] != d_hash:
                        raise ValueError("idempotency_key was already used for a different ticket draft.")
                    db.commit()
                    self._audit(
                        "create_ticket",
                        "idempotent_replay",
                        equipment_id,
                        existing["ticket_id"],
                        detail="glpi existing ticket returned",
                    )
                    return {
                        "source": GLPI_SOURCE,
                        "real_system_connected": True,
                        "created": False,
                        "ticket": {
                            "ticket_id": existing["ticket_id"],
                            "equipment_id": existing["equipment_id"],
                            "title": existing["title"],
                            "status": existing["status"],
                            "created_at": existing["created_at"],
                        },
                    }

                approval = db.execute(
                    "SELECT * FROM glpi_approvals WHERE token_hash=? AND draft_hash=? AND consumed_at IS NULL",
                    (token_hash, d_hash),
                ).fetchone()
                if not approval:
                    raise ApprovalRequired("A matching, unused human approval is required before ticket creation.")
                approved_by = approval["approved_by"]

            # Perform external GLPI Ticket creation after local token validation
            glpi_title = f"[{equipment_id}] {draft['title']}" if equipment_id not in draft["title"] else draft["title"]
            glpi_content = (
                f"{draft['description']}\n\n"
                f"---\nÉquipement : {equipment_id}\n"
                f"Approuvé par : {approved_by}\n"
                f"Clé d'idempotence : {draft['idempotency_key']}"
            )
            created_resp = self._request(
                "POST",
                "/Ticket",
                json_body={"input": {"name": glpi_title[:250], "content": glpi_content, "type": 1, "urgency": 3}},
            )
            raw_id = (created_resp or {}).get("id")
            if raw_id is None:
                raise GlpiError(f"GLPI POST /Ticket did not return an id: {created_resp}")
            ticket_id = f"GLPI-{raw_id}"
            created_at = datetime.now(timezone.utc).isoformat()

            # Best-effort link ticket to GLPI asset if registered
            asset = self._resolve_asset(equipment_id)
            if asset:
                itemtype, item_id = asset
                try:
                    self._request(
                        "POST",
                        f"/Ticket/{raw_id}/Item_Ticket",
                        json_body={"input": {"tickets_id": int(raw_id), "itemtype": itemtype, "items_id": item_id}},
                    )
                except GlpiError:
                    pass

            with self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "UPDATE glpi_approvals SET consumed_at=? WHERE token_hash=?",
                    (created_at, token_hash),
                )
                db.execute(
                    "INSERT INTO glpi_idempotency VALUES(?,?,?,?,?,?,?)",
                    (draft["idempotency_key"], d_hash, ticket_id, equipment_id, draft["title"], "open", created_at),
                )
                db.commit()

            self._audit("create_ticket", "success", equipment_id, ticket_id, detail="glpi ticket created after approval")
            return {
                "source": GLPI_SOURCE,
                "real_system_connected": True,
                "created": True,
                "ticket": {
                    "ticket_id": ticket_id,
                    "equipment_id": equipment_id,
                    "title": draft["title"],
                    "status": "open",
                    "created_at": created_at,
                },
            }
        except Exception as exc:
            self._audit("create_ticket", "error", equipment_id, detail=type(exc).__name__)
            raise

    def close(self) -> None:
        if self._session_token:
            try:
                self._client.get(
                    f"{self.api_url}/killSession",
                    headers={"App-Token": self._app_token, "Session-Token": self._session_token},
                )
            except Exception:
                pass
            self._session_token = None
        if self._owns_client:
            self._client.close()


def build_maintenance_adapter(settings: Settings) -> MaintenanceAdapter:
    """Factory selecting either LocalMaintenanceAdapter (default) or GlpiMaintenanceAdapter."""
    if settings.ticketing_backend == "glpi":
        return GlpiMaintenanceAdapter(
            base_url=settings.glpi_url or "",
            app_token=settings.glpi_app_token or "",
            user_token=settings.glpi_user_token or "",
            state_db=settings.maintenance_db,
            verify_ssl=settings.glpi_verify_ssl,
            timeout_s=settings.glpi_timeout_s,
        )
    return LocalMaintenanceAdapter(settings.maintenance_db)
