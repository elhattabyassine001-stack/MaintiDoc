"""Local authentication (Argon2id + HS256 JWT), RBAC, and audit logging.

This module is intentionally UI-agnostic so both the Streamlit app (M5/M6)
and the FastAPI backend (M7) enforce the exact same identity and authorization
boundaries.
"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

ROLES = ("viewer", "technician", "approver", "admin")

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"docs:read"}),
    "technician": frozenset({"docs:read", "mcp:read", "tickets:draft"}),
    "approver": frozenset({"docs:read", "mcp:read", "tickets:draft", "tickets:approve"}),
    "admin": frozenset({"docs:read", "mcp:read", "tickets:draft", "tickets:approve", "docs:manage", "users:manage"}),
}

# Local prototype accounts created only via explicit CLI or MAINTIDOC_AUTO_SEED_DEMO=1.
DEMO_ACCOUNTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("viewer", "viewer123", "viewer", ("public",)),
    ("tech", "tech123", "technician", ("public", "san-ops")),
    ("approver", "approver123", "approver", ("public", "san-ops")),
    ("admin", "admin123", "admin", ("public", "san-ops", "admins")),
)

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,47}$")
_GROUP_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_JWT_LIKE_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
_TOKEN_PARAM_RE = re.compile(r"(approval_token|jwt_secret|password|bearer)\s*[:=]\s*['\"]?[^\s,'\"]+['\"]?", re.I)


class AuthenticationError(PermissionError):
    """Raised when credentials or JWT tokens are missing, expired, or invalid."""


class AuthorizationError(PermissionError):
    """Raised when an authenticated principal lacks a required role, group, or ownership."""


@dataclass(frozen=True)
class Principal:
    user_id: str
    username: str
    role: str
    groups: tuple[str, ...]

    def has_permission(self, permission: str) -> bool:
        return permission in ROLE_PERMISSIONS.get(self.role, frozenset())

    def require(self, permission: str) -> None:
        if not self.has_permission(permission):
            raise AuthorizationError(
                f"Permission '{permission}' requise (rôle actuel : '{self.role}')."
            )

    def can_access_groups(self, doc_groups: Iterable[str]) -> bool:
        normalized = {g.strip().casefold() for g in doc_groups if str(g).strip()}
        if not normalized:
            return False
        return bool(set(self.groups) & normalized)


def normalize_groups(groups: Iterable[str]) -> list[str]:
    clean: list[str] = []
    for raw in groups:
        value = str(raw).strip().casefold()
        if not value:
            continue
        if not _GROUP_RE.fullmatch(value):
            raise ValueError(
                f"Groupe d'accès invalide : '{raw}' (lettres minuscules, chiffres, '-' ou '_')."
            )
        if value not in clean:
            clean.append(value)
    if not clean:
        raise ValueError("Au moins un groupe d'accès est requis.")
    return sorted(clean)


def redact_secrets(text: str) -> str:
    """Remove JWTs or token-like key/value pairs from traces or error strings."""
    cleaned = _JWT_LIKE_RE.sub("[REDACTED_JWT]", text or "")
    return _TOKEN_PARAM_RE.sub(r"\1=[REDACTED]", cleaned)


def load_or_create_jwt_secret(configured: str | None, secret_file: Path) -> str:
    if configured:
        if len(configured) < 24:
            raise ValueError("MAINTIDOC_JWT_SECRET must be at least 24 characters long.")
        return configured
    if secret_file.exists():
        stored = secret_file.read_text(encoding="utf-8").strip()
        if len(stored) >= 24:
            return stored
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_urlsafe(48)
    secret_file.write_text(generated, encoding="utf-8")
    return generated


class AuthStore:
    """SQLite-backed local identity store with Argon2id hashing and JWT tokens."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        jwt_secret: str,
        jwt_ttl_seconds: int = 28800,
    ) -> None:
        if len(jwt_secret) < 24:
            raise ValueError("jwt_secret must contain at least 24 characters.")
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._jwt_secret = jwt_secret
        self.jwt_ttl_seconds = max(60, int(jwt_ttl_seconds))
        self._hasher = PasswordHasher()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    groups_json TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS security_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    occurred_at TEXT NOT NULL,
                    actor_id TEXT,
                    actor_username TEXT,
                    actor_role TEXT,
                    action TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    correlation_id TEXT,
                    detail TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS thread_owners (
                    thread_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_threads (
                    thread_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    document_id TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_messages_thread ON chat_messages(thread_id, id);
                """
            )

    def audit(
        self,
        *,
        action: str,
        outcome: str,
        principal: Principal | None = None,
        actor_username: str | None = None,
        correlation_id: str | None = None,
        detail: str = "",
    ) -> None:
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO security_audit(
                    occurred_at, actor_id, actor_username, actor_role, action, outcome, correlation_id, detail
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    principal.user_id if principal else None,
                    principal.username if principal else actor_username,
                    principal.role if principal else None,
                    action,
                    outcome,
                    correlation_id,
                    redact_secrets(detail)[:300],
                ),
            )

    def get_thread_owner(self, thread_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT user_id FROM thread_owners WHERE thread_id=?", (thread_id,)).fetchone()
        return str(row["user_id"]) if row else None

    def claim_thread_owner(self, thread_id: str, user_id: str) -> str:
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO thread_owners(thread_id, user_id, created_at) VALUES(?, ?, ?)",
                (thread_id, user_id, datetime.now(timezone.utc).isoformat()),
            )
            row = db.execute("SELECT user_id FROM thread_owners WHERE thread_id=?", (thread_id,)).fetchone()
        return str(row["user_id"])

    def save_chat_message(
        self,
        *,
        thread_id: str,
        user_id: str,
        role: str,
        payload: dict[str, Any],
        title: str | None = None,
        document_id: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        clean_payload = {k: v for k, v in payload.items() if k != "photo"}
        if payload.get("photo"):
            clean_payload["has_photo"] = True
        with self._connect() as db:
            existing = db.execute(
                "SELECT title, document_id FROM chat_threads WHERE thread_id=?", (thread_id,)
            ).fetchone()
            if existing is None:
                clean_title = (title or "Nouvelle conversation").strip()[:72] or "Nouvelle conversation"
                db.execute(
                    "INSERT INTO chat_threads(thread_id, user_id, title, document_id, updated_at) VALUES(?, ?, ?, ?, ?)",
                    (thread_id, user_id, clean_title, document_id, now),
                )
            else:
                db.execute(
                    "UPDATE chat_threads SET updated_at=?, document_id=COALESCE(?, document_id) WHERE thread_id=?",
                    (now, document_id, thread_id),
                )
            db.execute(
                "INSERT INTO chat_messages(thread_id, role, payload_json, created_at) VALUES(?, ?, ?, ?)",
                (thread_id, role, json.dumps(clean_payload, ensure_ascii=False), now),
            )

    def list_user_threads(self, user_id: str, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT t.thread_id, t.title, t.document_id, t.updated_at,
                       (SELECT COUNT(*) FROM chat_messages m WHERE m.thread_id = t.thread_id) AS message_count
                FROM chat_threads t
                WHERE t.user_id = ?
                ORDER BY t.updated_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_thread_messages(self, thread_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT role, payload_json, created_at FROM chat_messages WHERE thread_id=? ORDER BY id ASC",
                (thread_id,),
            ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            data = json.loads(row["payload_json"])
            data["role"] = row["role"]
            data["created_at"] = row["created_at"]
            messages.append(data)
        return messages

    def delete_chat_thread(self, thread_id: str, user_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM chat_messages WHERE thread_id=?", (thread_id,))
            db.execute("DELETE FROM chat_threads WHERE thread_id=? AND user_id=?", (thread_id, user_id))
            db.execute("DELETE FROM thread_owners WHERE thread_id=? AND user_id=?", (thread_id, user_id))

    def user_count(self) -> int:
        with self._connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def create_user(
        self,
        *,
        username: str,
        password: str,
        role: str,
        groups: Iterable[str],
    ) -> Principal:
        clean_user = username.strip()
        if not _USERNAME_RE.fullmatch(clean_user):
            raise ValueError("Nom d'utilisateur invalide (2–48 caractères alphanumériques, '.', '_' ou '-').")
        if len(password) < 6:
            raise ValueError("Le mot de passe doit contenir au moins 6 caractères.")
        if role not in ROLES:
            raise ValueError(f"Rôle invalide : '{role}'. Attendus : {', '.join(ROLES)}.")
        clean_groups = normalize_groups(groups)
        user_id = f"usr_{uuid.uuid4().hex[:12]}"
        pw_hash = self._hasher.hash(password)
        created_at = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as db:
                db.execute(
                    "INSERT INTO users(user_id, username, password_hash, role, groups_json, active, created_at) VALUES(?,?,?,?,?,1,?)",
                    (user_id, clean_user, pw_hash, role, json.dumps(clean_groups), created_at),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"L'utilisateur '{clean_user}' existe déjà.") from exc
        principal = Principal(user_id=user_id, username=clean_user, role=role, groups=tuple(clean_groups))
        self.audit(action="user_create", outcome="success", principal=principal, detail=f"groups={clean_groups}")
        return principal

    def seed_demo_users(self) -> list[str]:
        """Idempotently create the local prototype demo users."""
        created: list[str] = []
        existing = {u["username"].casefold() for u in self.list_users()}
        for username, password, role, groups in DEMO_ACCOUNTS:
            if username.casefold() not in existing:
                self.create_user(username=username, password=password, role=role, groups=groups)
                created.append(username)
        return created

    def list_users(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT user_id, username, role, groups_json, active, created_at FROM users ORDER BY username COLLATE NOCASE"
            ).fetchall()
        return [
            {
                "user_id": row["user_id"],
                "username": row["username"],
                "role": row["role"],
                "groups": json.loads(row["groups_json"]),
                "active": bool(row["active"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def set_active(self, username: str, active: bool) -> None:
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE users SET active=? WHERE username=? COLLATE NOCASE",
                (1 if active else 0, username.strip()),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Utilisateur introuvable : {username}")
        self.audit(action="user_status", outcome="success", actor_username=username.strip(), detail=f"active={active}")

    @staticmethod
    def _row_to_principal(row: sqlite3.Row) -> Principal:
        return Principal(
            user_id=row["user_id"],
            username=row["username"],
            role=row["role"],
            groups=tuple(json.loads(row["groups_json"])),
        )

    def authenticate(self, username: str, password: str) -> tuple[Principal, str]:
        clean_user = username.strip()
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM users WHERE username=? COLLATE NOCASE", (clean_user,)
            ).fetchone()
        if row is None or not row["active"]:
            self.audit(action="login", outcome="rejected", actor_username=clean_user, detail="unknown_or_inactive")
            raise AuthenticationError("Identifiants invalides ou compte désactivé.")
        try:
            self._hasher.verify(row["password_hash"], password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            self.audit(action="login", outcome="rejected", actor_username=clean_user, detail="bad_password")
            raise AuthenticationError("Identifiants invalides ou compte désactivé.")
        if self._hasher.check_needs_rehash(row["password_hash"]):
            new_hash = self._hasher.hash(password)
            with self._connect() as db:
                db.execute("UPDATE users SET password_hash=? WHERE user_id=?", (new_hash, row["user_id"]))
        principal = self._row_to_principal(row)
        token = self.issue_token(principal)
        self.audit(action="login", outcome="success", principal=principal, detail="jwt_issued")
        return principal, token

    def issue_token(self, principal: Principal, *, ttl_seconds: int | None = None) -> str:
        now = datetime.now(timezone.utc)
        ttl = self.jwt_ttl_seconds if ttl_seconds is None else int(ttl_seconds)
        payload = {
            "sub": principal.user_id,
            "username": principal.username,
            "role": principal.role,
            "groups": list(principal.groups),
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(seconds=ttl)).timestamp()),
        }
        return str(jwt.encode(payload, self._jwt_secret, algorithm="HS256"))

    def verify_token(self, token: str) -> Principal:
        if not token or not token.strip():
            raise AuthenticationError("Jeton d'authentification manquant.")
        try:
            payload = jwt.decode(token.strip(), self._jwt_secret, algorithms=["HS256"])
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError("Session expirée : veuillez vous reconnecter.") from exc
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Jeton d'authentification invalide.") from exc
        user_id = str(payload.get("sub") or "")
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE user_id=? AND active=1", (user_id,)).fetchone()
        if row is None:
            raise AuthenticationError("Compte introuvable ou désactivé.")
        return self._row_to_principal(row)

    def recent_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT occurred_at, actor_id, actor_username, actor_role, action, outcome, correlation_id, detail "
                "FROM security_audit ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(row) for row in rows]
