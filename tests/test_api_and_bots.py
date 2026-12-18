"""Integration tests for FastAPI backend, durable SqliteSaver restart, API client, WhatsApp & bots."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from maintidoc.api import create_app
from maintidoc.api_client import MaintiDocAPIClient
from maintidoc.config import Settings
from maintidoc.security import AuthorizationError
from maintidoc.service import MaintiDocService
from maintidoc.telegram_bot import TelegramBotSessionStore, format_bot_reply, parse_callback_action

PDF_PATH = Path(__file__).resolve().parent.parent / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"


class _FakeEncoders:
    def encode_text(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 1024), dtype=np.float32)
        for i, txt in enumerate(texts):
            for tok in txt.lower().split():
                out[i, hash(tok) % 1024] += 1.0
            n = float(np.linalg.norm(out[i]))
            if n:
                out[i] /= n
        return out

    def encode_clip_text(self, texts: list[str]) -> np.ndarray:
        out = np.ones((len(texts), 512), dtype=np.float32)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out

    def encode_images(self, images: list[bytes]) -> np.ndarray:
        return self.encode_clip_text(["img"] * len(images))


class _FakeLLM:
    model = "fake-qwen3.5"

    def __init__(self) -> None:
        self.seen_images: list[list[bytes]] = []

    def health(self) -> dict[str, Any]:
        return {"reachable": True, "model_present": True}

    def chat_json(self, *, system: str, user: str, schema: dict[str, Any], images=None, num_predict=256) -> dict[str, Any]:
        if images:
            self.seen_images.append(list(images))
        props = schema.get("properties", {})
        if "intent" in props:
            low = user.lower()
            if "ticket" in low or "brouillon" in low:
                return {"intent": "create_ticket", "search_query": "AL-01 panne chemin Fabric A", "equipment_id": "SAN-LAB-2000"}
            return {"intent": "documentation", "search_query": "AL-01 voyant orange", "equipment_id": "SAN-LAB-2000"}
        if "title" in props and "evidence_tags" in props:
            return {
                "equipment_id": "SAN-LAB-2000",
                "title": "Alarme AL-01 sur Fabric A",
                "description": "Panne de chemin redondant détectée (AL-01).",
                "evidence_tags": ["E1"],
            }
        return {
            "status": "answered",
            "answer": "L'alarme AL-01 indique une perte de chemin redondant sur Fabric A [E1].",
            "citations": ["E1"],
            "uncertainties": [],
            "clarification_question": None,
        }


class _FakeTranscriber:
    def __init__(self, mapping: dict[bytes, str] | None = None) -> None:
        self.mapping = mapping or {}

    def warm_up(self) -> None:
        return None

    def transcribe(self, audio_bytes: bytes, *, language: str | None = None) -> dict[str, Any]:
        from maintidoc.speech import SpeechError

        if not audio_bytes:
            raise SpeechError("Fichier audio vide.")
        txt = self.mapping.get(audio_bytes, "Quel est le sens de AL-01 ?")
        return {"text": txt, "language": language or "fr", "duration_s": 1.25}


def _make_service(tmp_path: Path, *, transcriber: Any | None = None) -> MaintiDocService:
    settings = Settings(
        data_dir=tmp_path,
        bundled_pdf=PDF_PATH,
        describe_figures=False,
        use_sqlite_checkpointer=True,
        jwt_secret="test-m7-jwt-secret-key-at-least-32-bytes-long",
    )
    svc = MaintiDocService(
        settings,
        encoders=_FakeEncoders(),
        llm=_FakeLLM(),
        transcriber=transcriber or _FakeTranscriber(),
    )
    svc.prepare()
    return svc


def test_durable_sqlite_checkpointer_survives_restart(tmp_path: Path) -> None:
    """A pending HITL approval and its thread ownership must survive a full service restart."""
    svc1 = _make_service(tmp_path)
    approver, _ = svc1.login("approver", "approver123")
    tech, _ = svc1.login("tech", "tech123")
    assert type(svc1.checkpointer).__name__ == "SqliteSaver"

    turn = svc1.ask("durable-thread-1", "Prépare un ticket pour l'alerte AL-01 sur SAN-LAB-2000", principal=approver)
    assert turn["status"] == "awaiting_approval"
    svc1.close()

    # Restart brand-new service pointing at the same SQLite data directory
    svc2 = _make_service(tmp_path)
    try:
        # Cross-user hijack must STILL be blocked after restart
        with pytest.raises(AuthorizationError):
            svc2.pending_approval("durable-thread-1", principal=tech)

        pending = svc2.pending_approval("durable-thread-1", principal=approver)
        assert pending is not None
        assert pending["draft"]["equipment_id"] == "SAN-LAB-2000"

        outcome = svc2.resume("durable-thread-1", {"approved": True}, principal=approver)
        assert outcome["status"] == "ticket_created"
        assert outcome["ticket_result"]["created"] is True
        assert "approver (approver)" in outcome["answer"]
    finally:
        svc2.close()


def test_fastapi_auth_rbac_hitl_and_client(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    app = create_app(service=svc, prepare_on_startup=False)
    try:
        with TestClient(app) as client:
            assert client.get("/health").json() == {"status": "ok"}
            ready = client.get("/ready")
            assert ready.status_code == 200
            assert ready.json()["checkpointer"] == "SqliteSaver"

            # Fail-closed without JWT
            assert client.get("/documents").status_code == 401
            assert client.get("/tickets/open").status_code == 401

            # Viewer cannot access MCP tickets
            v_tok = client.post("/auth/login", json={"username": "viewer", "password": "viewer123"}).json()["access_token"]
            assert client.get("/tickets/open", headers={"Authorization": f"Bearer {v_tok}"}).status_code == 403

            # Technician can draft a ticket, but gets 403 trying to approve it
            t_tok = client.post("/auth/login", json={"username": "tech", "password": "tech123"}).json()["access_token"]
            t_headers = {"Authorization": f"Bearer {t_tok}"}
            draft_res = client.post(
                "/chat",
                headers=t_headers,
                json={"thread_id": "api-t-1", "message": "Prépare un ticket pour AL-01"},
            )
            assert draft_res.status_code == 200
            assert draft_res.json()["status"] == "awaiting_approval"
            assert draft_res.json()["pending_approval"]["can_approve"] is False

            denied = client.post("/threads/api-t-1/approval", headers=t_headers, json={"approved": True})
            assert denied.status_code == 403

            # Approver drafts and approves via MaintiDocAPIClient over the same FastAPI app
            api_client = MaintiDocAPIClient("http://testserver", client=client)
            approver, _ = api_client.login("approver", "approver123")
            docs = api_client.list_documents(principal=approver)
            assert len(docs) == 1

            turn = api_client.ask("api-a-1", "Prépare un ticket pour AL-01", principal=approver)
            assert turn["status"] == "awaiting_approval"
            approved = api_client.resume("api-a-1", {"approved": True}, principal=approver)
            assert approved["status"] == "ticket_created"
            assert approved["ticket_result"]["ticket"]["ticket_id"].startswith("LOCAL-")

            # Persistent chat history is scoped per user and blocks cross-user reads
            threads = api_client.list_threads(principal=approver)
            assert any(t["thread_id"] == "api-a-1" for t in threads)
            msgs = api_client.get_thread_messages("api-a-1", principal=approver)
            assert len(msgs) == 3  # user ask + awaiting_approval + ticket_created
            assert client.get("/threads/api-a-1/messages", headers=t_headers).status_code == 403
            api_client.delete_thread("api-a-1", principal=approver)
            assert not any(t["thread_id"] == "api-a-1" for t in api_client.list_threads(principal=approver))
    finally:
        svc.close()


def test_whatsapp_webhook_meta_and_twilio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "my-verify-tok")
    monkeypatch.setenv("WHATSAPP_APP_SECRET", "my-meta-secret")
    svc = _make_service(tmp_path)
    app = create_app(service=svc, prepare_on_startup=False)
    try:
        with TestClient(app) as client:
            ok = client.get(
                "/webhooks/whatsapp",
                params={"hub.mode": "subscribe", "hub.verify_token": "my-verify-tok", "hub.challenge": "ch-99"},
            )
            assert ok.status_code == 200 and ok.text == "ch-99"

            bad = client.get(
                "/webhooks/whatsapp",
                params={"hub.mode": "subscribe", "hub.verify_token": "wrong", "hub.challenge": "ch-99"},
            )
            assert bad.status_code == 403

            # Meta Cloud API JSON payload with valid HMAC signature
            meta_payload = json.dumps({
                "entry": [{
                    "changes": [{
                        "value": {
                            "messages": [{"from": "33600000001", "type": "text", "text": {"body": "Quel est le sens de AL-01 ?"}}]
                        }
                    }]
                }]
            }).encode("utf-8")
            sig = "sha256=" + hmac.new(b"my-meta-secret", meta_payload, hashlib.sha256).hexdigest()

            assert client.post(
                "/webhooks/whatsapp",
                content=meta_payload,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=bad"},
            ).status_code == 401

            resp = client.post(
                "/webhooks/whatsapp",
                content=meta_payload,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": sig},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["received"] == 1
            assert "AL-01" in data["replies"][0]["reply"]

            # Twilio form-encoded payload returns TwiML XML
            tw = client.post(
                "/webhooks/whatsapp",
                data={"From": "whatsapp:+33600000002", "Body": "Quel est le sens de AL-01 ?"},
            )
            assert tw.status_code == 200
            assert "application/xml" in tw.headers["content-type"]
            assert "<Response><Message>" in tw.text
    finally:
        svc.close()


def test_bot_formatting_and_session_helpers() -> None:
    assert parse_callback_action("approve:tg-123") == ("approve", "tg-123")
    assert parse_callback_action("reject:tg-123") == ("reject", "tg-123")
    assert parse_callback_action("invalid") is None

    formatted = format_bot_reply({
        "transcript": "Que signifie l'événement 551 ?",
        "answer": "Voir [E1].",
        "citations": ["E1"],
        "evidence_pack": [{"tag": "E1", "label": "Tableau 28 (p. 120)"}],
        "pending_approval": {"draft": {"equipment_id": "ME5024-01", "title": "PSU", "description": "Event 551"}},
    })
    assert "🎤 « Que signifie l'événement 551 ? »" in formatted
    assert "[Tableau 28 (p. 120)]" in formatted
    assert "ME5024-01" in formatted

    store = TelegramBotSessionStore(api=None, allowed_user_ids={101})  # type: ignore[arg-type]
    assert store.is_allowed(101) is True
    assert store.is_allowed(999) is False


def test_multimodal_endpoint_and_api_client_photo(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    app = create_app(service=svc, prepare_on_startup=False)
    fake_photo = b"\x89PNG\r\n\x1a\nFAKE_LED_PHOTO_BYTES"
    try:
        with TestClient(app) as client:
            api_client = MaintiDocAPIClient("http://testserver", client=client)
            approver, _ = api_client.login("approver", "approver123")

            # Photo-only query (empty message) via MaintiDocAPIClient -> POST /chat/multimodal
            turn = api_client.ask("mm-1", "", principal=approver, photo=fake_photo)
            assert turn["status"] == "answered"
            assert any(fake_photo in imgs for imgs in svc.llm.seen_images)
    finally:
        svc.close()


def test_whatsapp_inbound_photos_twilio_and_meta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "my-verify-tok")
    monkeypatch.setenv("WHATSAPP_APP_SECRET", "my-meta-secret")
    monkeypatch.setenv("WHATSAPP_ACCESS_TOKEN", "meta-token")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC123")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "secret-tw")

    twilio_jpg = b"\xff\xd8\xff\xe0FAKE_TWILIO_PHOTO"
    meta_png = b"\x89PNG\r\n\x1a\nFAKE_META_PHOTO"

    class _FakeHttpResp:
        def __init__(self, status_code: int, content: bytes = b"", payload: dict[str, Any] | None = None) -> None:
            self.status_code = status_code
            self.content = content
            self._payload = payload or {}

        def json(self) -> dict[str, Any]:
            return self._payload

    def _fake_httpx_get(url: str, **kwargs: Any) -> _FakeHttpResp:
        if "twilio.com" in url:
            assert kwargs.get("auth") == ("AC123", "secret-tw")
            return _FakeHttpResp(200, content=twilio_jpg)
        if url.endswith("/media-42"):
            return _FakeHttpResp(200, payload={"url": "https://lookaside.fbsbx.com/img-42"})
        if "lookaside.fbsbx.com" in url:
            return _FakeHttpResp(200, content=meta_png)
        return _FakeHttpResp(404)

    monkeypatch.setattr("maintidoc.api.httpx.get", _fake_httpx_get)

    svc = _make_service(tmp_path)
    app = create_app(service=svc, prepare_on_startup=False)
    try:
        with TestClient(app) as client:
            # 1. Twilio photo-only inbound webhook
            tw = client.post(
                "/webhooks/whatsapp",
                data={
                    "From": "whatsapp:+33600000010",
                    "Body": "",
                    "NumMedia": "1",
                    "MediaUrl0": "https://api.twilio.com/media/IMG1",
                    "MediaContentType0": "image/jpeg",
                },
            )
            assert tw.status_code == 200
            assert "<Response><Message>" in tw.text
            assert any(twilio_jpg in imgs for imgs in svc.llm.seen_images)

            # 2. Meta Cloud API inbound image webhook
            meta_payload = json.dumps({
                "entry": [{
                    "changes": [{
                        "value": {
                            "messages": [{
                                "from": "33600000011",
                                "type": "image",
                                "image": {"id": "media-42", "caption": "Que signifie ce voyant ?"},
                            }]
                        }
                    }]
                }]
            }).encode("utf-8")
            sig = "sha256=" + hmac.new(b"my-meta-secret", meta_payload, hashlib.sha256).hexdigest()
            resp = client.post(
                "/webhooks/whatsapp",
                content=meta_payload,
                headers={"Content-Type": "application/json", "X-Hub-Signature-256": sig},
            )
            assert resp.status_code == 200
            assert resp.json()["received"] == 1
            assert any(meta_png in imgs for imgs in svc.llm.seen_images)
    finally:
        svc.close()


def test_load_dotenv_file_and_multi_agent_api_ready(tmp_path: Path, monkeypatch) -> None:
    import os
    from maintidoc.config import load_dotenv_file

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "MAINTIDOC_TEST_DOTENV_A=hello_bot\n"
        "MAINTIDOC_TEST_DOTENV_B='quoted_val'\n"
        "MAINTIDOC_TEST_DOTENV_KEEP=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("MAINTIDOC_TEST_DOTENV_A", raising=False)
    monkeypatch.delenv("MAINTIDOC_TEST_DOTENV_B", raising=False)
    monkeypatch.setenv("MAINTIDOC_TEST_DOTENV_KEEP", "already_set")

    loaded = load_dotenv_file(env_file)
    assert loaded == 2
    assert os.environ["MAINTIDOC_TEST_DOTENV_A"] == "hello_bot"
    assert os.environ["MAINTIDOC_TEST_DOTENV_B"] == "quoted_val"
    assert os.environ["MAINTIDOC_TEST_DOTENV_KEEP"] == "already_set"

    svc = _make_service(tmp_path)
    app = create_app(service=svc, prepare_on_startup=False)
    try:
        with TestClient(app) as client:
            api_client = MaintiDocAPIClient("http://testserver", client=client)
            approver, _ = api_client.login("approver", "approver123")
            st = api_client.status(principal=approver)
            assert set(st["agents"]) == {"supervisor", "doc_rag_agent", "ops_itsm_agent"}
    finally:
        svc.close()


def test_voice_transcribe_chat_audio_and_voice_hitl(tmp_path: Path) -> None:
    audio_qa = b"OggS-FAKE-AUDIO-QA"
    audio_ticket = b"OggS-FAKE-AUDIO-TICKET"
    audio_approve = b"OggS-FAKE-AUDIO-APPROVE"
    fake_stt = _FakeTranscriber({
        audio_qa: "Quel est le sens de AL-01 ?",
        audio_ticket: "Prépare un ticket pour l'alerte AL-01",
        audio_approve: "Approuver !",
    })
    svc = _make_service(tmp_path, transcriber=fake_stt)
    app = create_app(service=svc, prepare_on_startup=False)
    try:
        with TestClient(app) as client:
            # Fail-closed without JWT
            assert client.post("/transcribe", files={"audio": ("v.ogg", audio_qa, "audio/ogg")}).status_code == 401
            assert (
                client.post(
                    "/chat/audio",
                    data={"thread_id": "v-0"},
                    files={"audio": ("v.ogg", audio_qa, "audio/ogg")},
                ).status_code
                == 401
            )

            api_client = MaintiDocAPIClient("http://testserver", client=client)
            approver, _ = api_client.login("approver", "approver123")
            tech, _ = api_client.login("tech", "tech123")

            # Empty audio returns 400 Bad Request
            bad_tr = client.post(
                "/transcribe",
                headers={"Authorization": f"Bearer {api_client._tokens[approver.user_id]}"},
                files={"audio": ("empty.ogg", b"", "audio/ogg")},
            )
            assert bad_tr.status_code == 400

            bad_chat = client.post(
                "/chat/audio",
                headers={"Authorization": f"Bearer {api_client._tokens[approver.user_id]}"},
                data={"thread_id": "v-bad"},
                files={"audio": ("empty.ogg", b"", "audio/ogg")},
            )
            assert bad_chat.status_code == 400

            # Standalone /transcribe works
            tr = api_client.transcribe_audio(audio_qa, principal=approver)
            assert tr["text"] == "Quel est le sens de AL-01 ?"

            # Voice Q&A via MaintiDocAPIClient -> POST /chat/audio
            qa_turn = api_client.ask_audio("voice-qa-1", audio_qa, principal=approver)
            assert qa_turn["status"] == "answered"
            assert qa_turn["transcript"] == "Quel est le sens de AL-01 ?"
            assert "AL-01" in qa_turn["answer"]
            assert qa_turn["citations"]

            # Audit trail recorded speech.transcribe
            admin, _ = api_client.login("admin", "admin123")
            audit_rows = api_client.recent_audit(20, principal=admin)
            assert any(r["action"] == "speech.transcribe" and r["outcome"] == "success" for r in audit_rows)

            # Voice ticket draft + voice approval (and verify tech cannot voice-approve)
            t_draft = api_client.ask_audio("voice-hitl-tech", audio_ticket, principal=tech)
            assert t_draft["status"] == "awaiting_approval"
            with pytest.raises(AuthorizationError):
                api_client.ask_audio("voice-hitl-tech", audio_approve, principal=tech)

            a_draft = api_client.ask_audio("voice-hitl-approver", audio_ticket, principal=approver)
            assert a_draft["status"] == "awaiting_approval"
            a_done = api_client.ask_audio("voice-hitl-approver", audio_approve, principal=approver)
            assert a_done["status"] == "ticket_created"
            assert a_done["transcript"] == "Approuver !"
            assert a_done["ticket_result"]["created"] is True
    finally:
        svc.close()


def test_speech_language_constrained_to_fr_en() -> None:
    from maintidoc.speech import SpeechTranscriber

    class _MockWhisper:
        def detect_language(self, *, audio):
            _ = audio
            return "ko", 0.62, [("ko", 0.62), ("fr", 0.28), ("en", 0.05)]

    tr = SpeechTranscriber(Settings())
    tr._model = _MockWhisper()
    chosen = tr._resolve_language(np.zeros(1600, dtype=np.float32), None)
    assert chosen == "fr"
    assert tr._resolve_language(np.zeros(1600, dtype=np.float32), "en") == "en"
