"""FastAPI HTTP backend wrapping MaintiDocService (Milestone 7).

Exposes authenticated REST endpoints for Streamlit (when MAINTIDOC_API_URL is set),
Telegram and Discord bots, WhatsApp Cloud API / Twilio webhooks, and external clients.
All authentication, RBAC, document ACLs, and HITL approval gates stay enforced inside
MaintiDocService (fail-closed).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .config import Settings, load_dotenv_file
from .logging_utils import configure_logging
from .security import ROLE_PERMISSIONS, AuthenticationError, AuthorizationError, Principal, redact_secrets
from .service import MaintiDocService


# ------------------------------------------------------------------ Schemas
class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    message: str = Field(default="", max_length=8000)
    document_id: str | None = None


class ApprovalDecisionRequest(BaseModel):
    approved: bool
    draft: dict[str, Any] | None = None
    reason: str | None = None


class DocumentAclRequest(BaseModel):
    access_groups: list[str] = Field(min_length=1)


class ModelSwitchRequest(BaseModel):
    model: str = Field(min_length=1, max_length=128)


# ------------------------------------------------------------------ Helpers
def _principal_dict(principal: Principal) -> dict[str, Any]:
    return {
        "user_id": principal.user_id,
        "username": principal.username,
        "role": principal.role,
        "groups": list(principal.groups),
        "permissions": sorted(ROLE_PERMISSIONS.get(principal.role, frozenset())),
    }


def _raise_http(exc: Exception) -> None:
    if isinstance(exc, AuthenticationError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    if isinstance(exc, AuthorizationError):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    if isinstance(exc, (KeyError, FileNotFoundError)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=redact_secrets(str(exc))) from exc


def _verify_meta_signature(raw_body: bytes, signature_header: str | None, app_secret: str) -> bool:
    if not app_secret:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(app_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header.strip())


def _format_whatsapp_reply(turn: dict[str, Any], thread_id: str) -> str:
    answer = str(turn.get("answer") or "").strip()
    pending = turn.get("pending_approval")
    if pending:
        draft = pending.get("draft") or {}
        if pending.get("can_approve"):
            return (
                f"{answer}\n\n"
                f"Équipement : {draft.get('equipment_id')}\n"
                f"Titre : {draft.get('title')}\n"
                f"Répondez « APPROUVER {thread_id} » ou « REFUSER {thread_id} »."
            )
        return (
            f"{answer}\n\n"
            f"Équipement : {draft.get('equipment_id')} | Titre : {draft.get('title')}"
        )
    if turn.get("clarification_question"):
        answer = f"{answer}\n\nQuestion : {turn['clarification_question']}"
    return answer or "Réponse vide."


# ------------------------------------------------------------------ App Factory
def create_app(service: MaintiDocService | None = None, *, prepare_on_startup: bool = True) -> FastAPI:
    """Build the MaintiDoc FastAPI application (injectable service for tests)."""
    if (
        service is None
        and "pytest" not in sys.modules
        and "PYTEST_CURRENT_TEST" not in os.environ
        and "PYTEST_VERSION" not in os.environ
    ):
        load_dotenv_file()
    settings = service.settings if service is not None else Settings()
    logger = configure_logging(settings.log_format)
    owns_service = service is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = service if service is not None else MaintiDocService(settings)
        app.state.service = svc
        if prepare_on_startup and svc.default_document_id is None:
            try:
                svc.prepare(progress=lambda m: logger.info("prepare: %s", m))
            except Exception as exc:
                logger.warning("Startup prepare deferred/failed: %s", redact_secrets(str(exc)))
        if (
            owns_service
            and "pytest" not in sys.modules
            and os.getenv("MAINTIDOC_PRELOAD_ENCODERS", "1") != "0"
        ):
            def _preload_encoders() -> None:
                t_warm = time.perf_counter()
                try:
                    svc.kb.encoders.warm_up()
                    logger.info("Encoders pre-loaded in %.1fs", time.perf_counter() - t_warm)
                except Exception as exc:
                    logger.warning("Encoder warm-up skipped: %s", redact_secrets(str(exc)))
                if not os.getenv("GROQ_API_KEY", "").strip():
                    try:
                        svc.transcriber.warm_up()
                        logger.info("Whisper STT pre-loaded (%s)", svc.settings.whisper_model)
                    except Exception as exc:
                        logger.warning("Whisper warm-up skipped: %s", redact_secrets(str(exc)))
                else:
                    logger.info("Whisper STT configured for Groq Cloud (whisper-large-v3-turbo)")

            threading.Thread(target=_preload_encoders, name="encoder-warmup", daemon=True).start()
        yield
        if owns_service:
            svc.close()

    app = FastAPI(
        title="MaintiDoc API",
        version="0.7.0",
        description="Multimodal Agentic RAG API for SAN/Storage Maintenance with RBAC, Document ACLs, MCP & GLPI.",
        lifespan=lifespan,
    )
    if service is not None:
        app.state.service = service

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        return response

    def get_service(request: Request) -> MaintiDocService:
        return request.app.state.service

    def get_principal(
        authorization: str | None = Header(default=None),
        svc: MaintiDocService = Depends(get_service),
    ) -> Principal:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Jeton Bearer manquant.",
            )
        token = authorization.split(" ", 1)[1].strip()
        try:
            return svc.verify_token(token)
        except AuthenticationError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

    # ------------------------------------------------------------ Health / Status
    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", tags=["system"])
    def ready(svc: MaintiDocService = Depends(get_service)) -> dict[str, Any]:
        counts = svc.store.counts()
        ollama = svc.llm.health()
        doc_ready = bool(svc.default_document_id)
        if not doc_ready:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Default manual not prepared.")
        default_doc = svc.kb.documents.get(svc.default_document_id) if svc.default_document_id else None
        return {
            "ready": True,
            "default_document_id": svc.default_document_id,
            "default_document_name": default_doc.name if default_doc else "manuel.pdf",
            "qdrant_counts": counts,
            "ollama_reachable": bool(ollama.get("reachable")),
            "ticketing_backend": getattr(svc.adapter, "source_name", "local_test_adapter"),
            "checkpointer": type(svc.checkpointer).__name__,
        }

    @app.get("/status", tags=["system"])
    def system_status(
        document_id: str | None = Query(default=None),
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        return svc.status(document_id=document_id, principal=principal)

    @app.post("/model", tags=["system"])
    def switch_model(
        body: ModelSwitchRequest,
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return svc.set_llm_model(body.model, principal=principal)
        except Exception as exc:
            _raise_http(exc)

    # ------------------------------------------------------------ Auth
    @app.post("/auth/login", tags=["auth"])
    def login(body: LoginRequest, svc: MaintiDocService = Depends(get_service)) -> dict[str, Any]:
        try:
            principal, token = svc.login(body.username, body.password)
        except Exception as exc:
            _raise_http(exc)
        return {"access_token": token, "token_type": "bearer", "user": _principal_dict(principal)}

    @app.get("/auth/me", tags=["auth"])
    def auth_me(principal: Principal = Depends(get_principal)) -> dict[str, Any]:
        return _principal_dict(principal)

    @app.get("/audit", tags=["auth"])
    def audit_log(
        limit: int = Query(default=20, ge=1, le=200),
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return {"items": svc.recent_audit(limit=limit, principal=principal)}
        except Exception as exc:
            _raise_http(exc)

    # ------------------------------------------------------------ Documents
    @app.get("/documents", tags=["documents"])
    def list_documents(
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return {"documents": svc.list_documents(principal=principal), "default_document_id": svc.default_document_id}
        except Exception as exc:
            _raise_http(exc)

    @app.post("/documents", tags=["documents"], status_code=status.HTTP_201_CREATED)
    async def upload_document(
        file: UploadFile = File(...),
        access_groups: str = Form(default="public"),
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        groups = [g.strip() for g in access_groups.split(",") if g.strip()] or ["public"]
        content = await file.read()
        try:
            index = svc.add_pdf(content, file.filename or "manual.pdf", principal=principal, access_groups=groups)
            return {
                "document_id": index.document_id,
                "name": index.name,
                "stats": index.stats,
                "access_groups": list(index.access_groups),
            }
        except Exception as exc:
            _raise_http(exc)

    @app.patch("/documents/{document_id}/acl", tags=["documents"])
    def update_document_acl(
        document_id: str,
        body: DocumentAclRequest,
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return svc.update_document_access_groups(document_id, body.access_groups, principal=principal)
        except Exception as exc:
            _raise_http(exc)

    @app.post("/documents/{document_id}/reindex", tags=["documents"])
    def reindex_document(
        document_id: str,
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            index = svc.reindex_document(document_id, principal=principal)
            return {"document_id": index.document_id, "name": index.name, "stats": index.stats}
        except Exception as exc:
            _raise_http(exc)

    @app.delete("/documents/{document_id}", tags=["documents"])
    def delete_document(
        document_id: str,
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, str]:
        try:
            svc.delete_document(document_id, principal=principal)
            return {"deleted": document_id}
        except Exception as exc:
            _raise_http(exc)

    @app.get("/figures", tags=["documents"])
    def get_figure(
        path: str = Query(min_length=1),
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> Response:
        try:
            principal.require("docs:read")
        except Exception as exc:
            _raise_http(exc)
        raw = svc.figure_bytes(path)
        if not raw:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Figure introuvable.")
        return Response(content=raw, media_type="image/png")

    # ------------------------------------------------------------ Chat & HITL
    @app.post("/chat", tags=["chat"])
    def chat_json(
        body: ChatRequest,
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return svc.ask(body.thread_id, body.message, principal=principal, document_id=body.document_id)
        except Exception as exc:
            _raise_http(exc)

    @app.post("/chat/multimodal", tags=["chat"])
    async def chat_multimodal(
        thread_id: str = Form(...),
        message: str = Form(default=""),
        document_id: str | None = Form(default=None),
        photo: UploadFile | None = File(default=None),
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        photo_bytes = await photo.read() if photo is not None else None
        try:
            return svc.ask(
                thread_id,
                message,
                principal=principal,
                document_id=document_id or None,
                photo=photo_bytes,
            )
        except Exception as exc:
            _raise_http(exc)

    @app.post("/transcribe", tags=["chat"])
    async def transcribe_audio(
        audio: UploadFile = File(...),
        language: str | None = Form(default=None),
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        raw = await audio.read()
        try:
            return svc.transcribe_audio(raw, principal=principal, language=language or None)
        except Exception as exc:
            _raise_http(exc)

    @app.post("/chat/audio", tags=["chat"])
    async def chat_audio(
        thread_id: str = Form(...),
        audio: UploadFile = File(...),
        message: str = Form(default=""),
        document_id: str | None = Form(default=None),
        language: str | None = Form(default=None),
        photo: UploadFile | None = File(default=None),
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        audio_bytes = await audio.read()
        photo_bytes = await photo.read() if photo is not None else None
        try:
            return svc.ask_audio(
                thread_id,
                audio_bytes,
                principal=principal,
                document_id=document_id or None,
                message=message,
                photo=photo_bytes,
                language=language or None,
            )
        except Exception as exc:
            _raise_http(exc)

    @app.get("/threads", tags=["chat"])
    def list_threads(
        limit: int = Query(default=25, ge=1, le=100),
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return {"threads": svc.list_threads(principal=principal, limit=limit)}
        except Exception as exc:
            _raise_http(exc)

    @app.get("/threads/{thread_id}/messages", tags=["chat"])
    def thread_messages(
        thread_id: str,
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return {"thread_id": thread_id, "messages": svc.get_thread_messages(thread_id, principal=principal)}
        except Exception as exc:
            _raise_http(exc)

    @app.delete("/threads/{thread_id}", tags=["chat"])
    def delete_thread(
        thread_id: str,
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, str]:
        try:
            svc.delete_thread(thread_id, principal=principal)
            return {"deleted": thread_id}
        except Exception as exc:
            _raise_http(exc)

    @app.get("/threads/{thread_id}/approval", tags=["chat"])
    def get_pending_approval(
        thread_id: str,
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return {"pending_approval": svc.pending_approval(thread_id, principal=principal)}
        except Exception as exc:
            _raise_http(exc)

    @app.post("/threads/{thread_id}/approval", tags=["chat"])
    def resolve_approval(
        thread_id: str,
        body: ApprovalDecisionRequest,
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            decision: dict[str, Any] = {"approved": body.approved}
            if body.draft is not None:
                decision["draft"] = body.draft
            if body.reason is not None:
                decision["reason"] = body.reason
            return svc.resume(thread_id, decision, principal=principal)
        except Exception as exc:
            _raise_http(exc)

    @app.get("/tickets/open", tags=["maintenance"])
    def open_tickets(
        equipment_id: str = Query(default=""),
        principal: Principal = Depends(get_principal),
        svc: MaintiDocService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return svc.open_tickets(equipment_id=equipment_id, principal=principal)
        except Exception as exc:
            _raise_http(exc)

    # ------------------------------------------------------------ WhatsApp Webhook (Meta Cloud API + Twilio)
    @app.get("/webhooks/whatsapp", tags=["webhooks"])
    def whatsapp_verify(
        hub_mode: str = Query(default="", alias="hub.mode"),
        hub_verify_token: str = Query(default="", alias="hub.verify_token"),
        hub_challenge: str = Query(default="", alias="hub.challenge"),
    ) -> Response:
        expected = os.getenv("WHATSAPP_VERIFY_TOKEN", "maintidoc-verify-token").strip()
        if hub_mode == "subscribe" and hmac.compare_digest(hub_verify_token, expected):
            return PlainTextResponse(content=hub_challenge)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid WhatsApp verify token.")

    @app.post("/webhooks/whatsapp", tags=["webhooks"])
    async def whatsapp_inbound(
        request: Request,
        x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
        svc: MaintiDocService = Depends(get_service),
    ) -> Any:
        raw_body = await request.body()
        content_type = (request.headers.get("content-type") or "").lower()

        # Resolve service account mapped to WhatsApp channel
        wa_user = os.getenv("WHATSAPP_BOT_USERNAME", "approver").strip()
        wa_pass = os.getenv("WHATSAPP_BOT_PASSWORD", "approver123").strip()
        try:
            principal, _ = svc.login(wa_user, wa_pass)
        except AuthenticationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

        def _download_whatsapp_media(
            url: str,
            *,
            headers: dict[str, str] | None = None,
            auth: tuple[str, str] | None = None,
        ) -> bytes | None:
            if not url:
                return None
            try:
                resp = httpx.get(url, headers=headers, auth=auth, follow_redirects=True, timeout=15.0)
                if resp.status_code == 200 and resp.content:
                    return resp.content
            except Exception as exc:
                logger.warning("WhatsApp media download failed: %s", redact_secrets(str(exc)))
            return None

        def _handle_wa_message(
            sender_id: str, text_body: str, photo_bytes: bytes | None = None
        ) -> tuple[str, dict[str, Any]]:
            thread_id = f"wa-{hashlib.sha256(sender_id.encode()).hexdigest()[:12]}"
            cleaned = text_body.strip()
            upper = cleaned.upper()
            if (upper.startswith("APPROUVER") or upper.startswith("APPROVE:")) and not photo_bytes:
                turn = svc.resume(thread_id, {"approved": True}, principal=principal)
            elif (upper.startswith("REFUSER") or upper.startswith("REJECT:")) and not photo_bytes:
                turn = svc.resume(
                    thread_id,
                    {"approved": False, "reason": "Création du ticket refusée via WhatsApp."},
                    principal=principal,
                )
            else:
                turn = svc.ask(thread_id, cleaned, principal=principal, photo=photo_bytes)
            return _format_whatsapp_reply(turn, thread_id), turn

        # Case 1: Twilio WhatsApp webhook (application/x-www-form-urlencoded)
        if "application/x-www-form-urlencoded" in content_type:
            form = await request.form()
            sender = str(form.get("From") or "whatsapp:unknown")
            body_text = str(form.get("Body") or "").strip()
            photo_bytes: bytes | None = None
            try:
                num_media = int(str(form.get("NumMedia") or "0") or "0")
            except ValueError:
                num_media = 0
            if num_media > 0:
                media_url = str(form.get("MediaUrl0") or "").strip()
                media_ct = str(form.get("MediaContentType0") or "").lower()
                if media_url and media_ct.startswith("image/"):
                    sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
                    tok = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
                    tw_auth = (sid, tok) if sid and tok else None
                    photo_bytes = _download_whatsapp_media(media_url, auth=tw_auth)
            if not body_text and not photo_bytes:
                return Response(content="<Response></Response>", media_type="application/xml")
            reply_text, _ = _handle_wa_message(sender, body_text, photo_bytes=photo_bytes)
            twiml = f"<Response><Message>{xml_escape(reply_text[:1500])}</Message></Response>"
            return Response(content=twiml, media_type="application/xml")

        # Case 2: Meta WhatsApp Cloud API webhook (application/json)
        app_secret = os.getenv("WHATSAPP_APP_SECRET", "").strip()
        if not _verify_meta_signature(raw_body, x_hub_signature_256, app_secret):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid X-Hub-Signature-256.")
        try:
            payload = json.loads(raw_body.decode("utf-8") or "{}")
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid JSON payload.") from exc

        replies: list[dict[str, Any]] = []
        access_token = os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip()
        phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()

        for entry in payload.get("entry") or []:
            for change in entry.get("changes") or []:
                value = change.get("value") or {}
                for msg in value.get("messages") or []:
                    sender = str(msg.get("from") or "unknown")
                    msg_type = msg.get("type")
                    text_body = ""
                    photo_bytes = None
                    if msg_type == "text":
                        text_body = str((msg.get("text") or {}).get("body") or "")
                    elif msg_type == "interactive":
                        btn = (msg.get("interactive") or {}).get("button_reply") or {}
                        text_body = str(btn.get("id") or btn.get("title") or "")
                    elif msg_type == "image":
                        img_obj = msg.get("image") or {}
                        text_body = str(img_obj.get("caption") or "")
                        media_id = str(img_obj.get("id") or "").strip()
                        if media_id and access_token:
                            try:
                                meta_resp = httpx.get(
                                    f"https://graph.facebook.com/v21.0/{media_id}",
                                    headers={"Authorization": f"Bearer {access_token}"},
                                    timeout=10.0,
                                )
                                if meta_resp.status_code == 200:
                                    media_url = str(meta_resp.json().get("url") or "").strip()
                                    photo_bytes = _download_whatsapp_media(
                                        media_url,
                                        headers={"Authorization": f"Bearer {access_token}"},
                                    )
                            except Exception as exc:
                                logger.warning("WhatsApp Meta media lookup failed: %s", redact_secrets(str(exc)))
                    if not text_body.strip() and not photo_bytes:
                        continue
                    reply_text, turn = _handle_wa_message(sender, text_body, photo_bytes=photo_bytes)
                    replies.append({"to": sender, "reply": reply_text, "status": turn.get("status")})
                    if access_token and phone_number_id:
                        try:
                            httpx.post(
                                f"https://graph.facebook.com/v21.0/{phone_number_id}/messages",
                                headers={"Authorization": f"Bearer {access_token}"},
                                json={
                                    "messaging_product": "whatsapp",
                                    "to": sender,
                                    "type": "text",
                                    "text": {"body": reply_text[:4000]},
                                },
                                timeout=10.0,
                            )
                        except Exception as exc:
                            logger.warning("WhatsApp Graph API send failed: %s", redact_secrets(str(exc)))

        return {"received": len(replies), "replies": replies}

    return app


app = create_app()
