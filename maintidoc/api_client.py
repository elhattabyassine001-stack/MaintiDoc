"""HTTP client adapter matching MaintiDocService methods for remote FastAPI mode.

Used by Streamlit (`app.py`) when `MAINTIDOC_API_URL` is configured (e.g. in Docker Compose),
and shared by the Telegram and Discord bot clients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import httpx

from .config import Settings
from .security import AuthenticationError, AuthorizationError, Principal


@dataclass
class RemoteDocumentStub:
    document_id: str
    name: str
    stats: dict[str, int]
    figures_described: bool
    access_groups: tuple[str, ...]
    eval_questions: list[dict[str, str]]


class MaintiDocAPIClient:
    """Thin authenticated httpx client talking to `maintidoc.api`."""

    def __init__(self, base_url: str, *, timeout_s: float = 240.0, client: httpx.Client | None = None) -> None:
        self.settings = Settings()
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout_s)
        self._tokens: dict[str, str] = {}
        self.default_document_id: str | None = None

    def _headers(self, principal: Principal | None = None, token: str | None = None) -> dict[str, str]:
        bearer = token or (self._tokens.get(principal.user_id) if principal else None)
        return {"Authorization": f"Bearer {bearer}"} if bearer else {}

    @staticmethod
    def _handle_error(resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        if resp.status_code == 401:
            raise AuthenticationError(str(detail))
        if resp.status_code == 403:
            raise AuthorizationError(str(detail))
        if resp.status_code == 404:
            raise KeyError(str(detail))
        if resp.status_code == 400:
            raise ValueError(str(detail))
        raise RuntimeError(f"API error {resp.status_code}: {detail}")

    def login(self, username: str, password: str) -> tuple[Principal, str]:
        resp = self._client.post("/auth/login", json={"username": username, "password": password})
        self._handle_error(resp)
        data = resp.json()
        u = data["user"]
        principal = Principal(
            user_id=u["user_id"],
            username=u["username"],
            role=u["role"],
            groups=tuple(u["groups"]),
        )
        token = data["access_token"]
        self._tokens[principal.user_id] = token
        return principal, token

    def verify_token(self, token: str) -> Principal:
        resp = self._client.get("/auth/me", headers=self._headers(token=token))
        self._handle_error(resp)
        u = resp.json()
        principal = Principal(
            user_id=u["user_id"],
            username=u["username"],
            role=u["role"],
            groups=tuple(u["groups"]),
        )
        self._tokens[principal.user_id] = token
        return principal

    def prepare(self, *, progress=lambda _m: None) -> RemoteDocumentStub:
        resp = self._client.get("/ready")
        self._handle_error(resp)
        data = resp.json()
        self.default_document_id = data.get("default_document_id")
        return RemoteDocumentStub(
            document_id=str(self.default_document_id or ""),
            name=str(data.get("default_document_name") or "manuel.pdf"),
            stats={},
            figures_described=False,
            access_groups=("public",),
            eval_questions=[],
        )

    def status(self, document_id: str | None = None, *, principal: Principal | None = None) -> dict[str, Any]:
        params = {"document_id": document_id} if document_id else {}
        resp = self._client.get("/status", params=params, headers=self._headers(principal))
        self._handle_error(resp)
        return resp.json()

    def set_llm_model(self, model_name: str, *, principal: Principal) -> dict[str, Any]:
        resp = self._client.post("/model", json={"model": model_name}, headers=self._headers(principal))
        self._handle_error(resp)
        return resp.json()

    def list_documents(self, *, principal: Principal) -> list[dict[str, Any]]:
        resp = self._client.get("/documents", headers=self._headers(principal))
        self._handle_error(resp)
        data = resp.json()
        if data.get("default_document_id"):
            self.default_document_id = data["default_document_id"]
        return list(data.get("documents") or [])

    def get_index(self, document_id: str, *, principal: Principal, progress=lambda _m: None) -> RemoteDocumentStub:
        st = self.status(document_id=document_id, principal=principal)
        doc = st.get("document") or {}
        if not doc:
            docs = self.list_documents(principal=principal)
            match = next((d for d in docs if d["document_id"] == document_id), None)
            if not match:
                raise KeyError(f"Document introuvable : {document_id}")
            return RemoteDocumentStub(
                document_id=match["document_id"],
                name=match["source_name"],
                stats={},
                figures_described=False,
                access_groups=tuple(match.get("access_groups") or ("public",)),
                eval_questions=[],
            )
        return RemoteDocumentStub(
            document_id=doc["document_id"],
            name=doc["name"],
            stats=doc.get("stats") or {},
            figures_described=bool(doc.get("figures_described")),
            access_groups=tuple(doc.get("access_groups") or ("public",)),
            eval_questions=list(doc.get("eval_questions") or []),
        )

    def add_pdf(
        self,
        content: bytes,
        filename: str,
        *,
        principal: Principal,
        access_groups: Iterable[str] = ("public",),
        progress=lambda _m: None,
    ) -> RemoteDocumentStub:
        resp = self._client.post(
            "/documents",
            files={"file": (filename, content, "application/pdf")},
            data={"access_groups": ",".join(access_groups)},
            headers=self._headers(principal),
        )
        self._handle_error(resp)
        data = resp.json()
        return RemoteDocumentStub(
            document_id=data["document_id"],
            name=data["name"],
            stats=data.get("stats") or {},
            figures_described=False,
            access_groups=tuple(data.get("access_groups") or ("public",)),
            eval_questions=[],
        )

    def update_document_access_groups(
        self, document_id: str, access_groups: Iterable[str], *, principal: Principal
    ) -> dict[str, Any]:
        resp = self._client.patch(
            f"/documents/{document_id}/acl",
            json={"access_groups": list(access_groups)},
            headers=self._headers(principal),
        )
        self._handle_error(resp)
        return resp.json()

    def reindex_document(self, document_id: str, *, principal: Principal, progress=lambda _m: None) -> RemoteDocumentStub:
        resp = self._client.post(f"/documents/{document_id}/reindex", headers=self._headers(principal))
        self._handle_error(resp)
        return self.get_index(document_id, principal=principal)

    def delete_document(self, document_id: str, *, principal: Principal) -> None:
        resp = self._client.delete(f"/documents/{document_id}", headers=self._headers(principal))
        self._handle_error(resp)

    def figure_bytes(self, image_path: str | None, *, principal: Principal | None = None) -> bytes | None:
        if not image_path:
            return None
        token = next(iter(self._tokens.values()), None) if principal is None else self._tokens.get(principal.user_id)
        if not token:
            return None
        resp = self._client.get("/figures", params={"path": image_path}, headers={"Authorization": f"Bearer {token}"})
        return resp.content if resp.status_code == 200 else None

    def open_tickets(self, equipment_id: str = "", *, principal: Principal) -> dict[str, Any]:
        params = {"equipment_id": equipment_id} if equipment_id else {}
        resp = self._client.get("/tickets/open", params=params, headers=self._headers(principal))
        self._handle_error(resp)
        return resp.json()

    def recent_audit(self, limit: int = 20, *, principal: Principal) -> list[dict[str, Any]]:
        resp = self._client.get("/audit", params={"limit": limit}, headers=self._headers(principal))
        self._handle_error(resp)
        return list(resp.json().get("items") or [])

    def list_threads(self, *, principal: Principal, limit: int = 25) -> list[dict[str, Any]]:
        resp = self._client.get("/threads", params={"limit": limit}, headers=self._headers(principal))
        self._handle_error(resp)
        return list(resp.json().get("threads") or [])

    def get_thread_messages(self, thread_id: str, *, principal: Principal) -> list[dict[str, Any]]:
        resp = self._client.get(f"/threads/{thread_id}/messages", headers=self._headers(principal))
        self._handle_error(resp)
        return list(resp.json().get("messages") or [])

    def delete_thread(self, thread_id: str, *, principal: Principal) -> None:
        resp = self._client.delete(f"/threads/{thread_id}", headers=self._headers(principal))
        self._handle_error(resp)

    def pending_approval(self, thread_id: str, *, principal: Principal) -> dict[str, Any] | None:
        resp = self._client.get(f"/threads/{thread_id}/approval", headers=self._headers(principal))
        self._handle_error(resp)
        return resp.json().get("pending_approval")

    def ask(
        self,
        thread_id: str,
        text: str,
        *,
        principal: Principal,
        document_id: str | None = None,
        photo: bytes | None = None,
    ) -> dict[str, Any]:
        if photo:
            files = {"photo": ("photo.png", photo, "image/png")}
            data = {"thread_id": thread_id, "message": text}
            if document_id:
                data["document_id"] = document_id
            resp = self._client.post("/chat/multimodal", data=data, files=files, headers=self._headers(principal))
        else:
            payload = {"thread_id": thread_id, "message": text, "document_id": document_id}
            resp = self._client.post("/chat", json=payload, headers=self._headers(principal))
        self._handle_error(resp)
        return resp.json()

    def transcribe_audio(
        self,
        audio: bytes,
        *,
        principal: Principal,
        filename: str = "voice.ogg",
        language: str | None = None,
    ) -> dict[str, Any]:
        files = {"audio": (filename, audio, "application/octet-stream")}
        data = {"language": language} if language else {}
        resp = self._client.post("/transcribe", data=data, files=files, headers=self._headers(principal))
        self._handle_error(resp)
        return resp.json()

    def ask_audio(
        self,
        thread_id: str,
        audio: bytes,
        *,
        principal: Principal,
        document_id: str | None = None,
        message: str = "",
        photo: bytes | None = None,
        filename: str = "voice.ogg",
        language: str | None = None,
    ) -> dict[str, Any]:
        files: dict[str, tuple[str, bytes, str]] = {"audio": (filename, audio, "application/octet-stream")}
        if photo:
            files["photo"] = ("photo.png", photo, "image/png")
        data: dict[str, str] = {"thread_id": thread_id, "message": message}
        if document_id:
            data["document_id"] = document_id
        if language:
            data["language"] = language
        resp = self._client.post("/chat/audio", data=data, files=files, headers=self._headers(principal))
        self._handle_error(resp)
        return resp.json()

    def resume(self, thread_id: str, decision: dict[str, Any], *, principal: Principal) -> dict[str, Any]:
        resp = self._client.post(
            f"/threads/{thread_id}/approval",
            json=decision,
            headers=self._headers(principal),
        )
        self._handle_error(resp)
        return resp.json()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
