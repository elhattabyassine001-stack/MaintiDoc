"""Application service façade wiring storage, retrieval, LLM, MCP, Auth/RBAC and LangGraph.

Both the Streamlit UI (`app.py`) and any future FastAPI / bot frontend talk to
`MaintiDocService` instead of reaching into Qdrant, Ollama or SQLite directly.
Every user-facing method requires an authenticated `Principal` (fail-closed).
"""

from __future__ import annotations

from dataclasses import replace
import sqlite3
from typing import Any, Iterable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .agent import build_agent
from .config import Settings
from .documents import DocumentLibrary
from .embeddings import Encoders
from .glpi_adapter import build_maintenance_adapter
from .knowledge import DocumentIndex, KnowledgeBase, Progress
from .llm import OllamaLLM
from .maintenance import MaintenanceAdapter
from .mcp_client import call_tool, list_tools
from .mcp_server import create_mcp_server
from .security import (
    AuthStore,
    AuthorizationError,
    Principal,
    load_or_create_jwt_secret,
)
from .speech import SpeechTranscriber
from .storage import QdrantEvidenceStore, file_sha256
from .text import fold

_VOICE_APPROVE = frozenset({
    "approuver",
    "approuve",
    "approve",
    "approved",
    "oui",
    "oui approuver",
    "oui approuve",
    "valider",
    "valide",
    "yes",
    "yes approve",
})

_VOICE_REJECT = frozenset({
    "refuser",
    "refuse",
    "reject",
    "non",
    "non refuser",
    "annuler",
    "annule",
    "no",
    "no reject",
    "cancel",
})


class MaintiDocService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        library: DocumentLibrary | None = None,
        store: QdrantEvidenceStore | None = None,
        encoders: Encoders | None = None,
        llm: OllamaLLM | None = None,
        doc_llm: OllamaLLM | None = None,
        ops_llm: OllamaLLM | None = None,
        adapter: MaintenanceAdapter | None = None,
        auth_store: AuthStore | None = None,
        transcriber: Any | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.library = library or DocumentLibrary(self.settings.documents_dir)
        self.store = store or QdrantEvidenceStore(
            self.settings.qdrant_dir,
            text_dimension=self.settings.text_dimension,
            visual_dimension=self.settings.visual_dimension,
            url=self.settings.qdrant_url,
        )
        self.encoders = encoders or Encoders(self.settings)
        self.llm = llm or OllamaLLM(self.settings)
        if doc_llm is not None:
            self.doc_llm = doc_llm
        elif llm is None and self.settings.doc_llm_model and self.settings.doc_llm_model != self.llm.model:
            self.doc_llm = OllamaLLM(replace(self.settings, llm_model=self.settings.doc_llm_model))
        else:
            self.doc_llm = self.llm
        if ops_llm is not None:
            self.ops_llm = ops_llm
        elif llm is None and self.settings.ops_llm_model and self.settings.ops_llm_model != self.llm.model:
            self.ops_llm = OllamaLLM(replace(self.settings, llm_model=self.settings.ops_llm_model))
        else:
            self.ops_llm = self.llm
        self.kb = KnowledgeBase(self.settings, self.store, self.library, self.encoders, self.llm)
        self.adapter: MaintenanceAdapter = adapter or build_maintenance_adapter(self.settings)
        self.mcp_server = create_mcp_server(self.adapter)
        if auth_store is not None:
            self.auth = auth_store
        else:
            secret = load_or_create_jwt_secret(self.settings.jwt_secret, self.settings.jwt_secret_file)
            self.auth = AuthStore(
                self.settings.auth_db,
                jwt_secret=secret,
                jwt_ttl_seconds=self.settings.jwt_ttl_seconds,
            )
        if self.settings.auto_seed_demo_users and self.auth.user_count() == 0:
            self.auth.seed_demo_users()

        self._checkpoint_conn: sqlite3.Connection | None = None
        if self.settings.use_sqlite_checkpointer:
            try:
                from langgraph.checkpoint.sqlite import SqliteSaver

                self.settings.checkpoints_db.parent.mkdir(parents=True, exist_ok=True)
                self._checkpoint_conn = sqlite3.connect(
                    str(self.settings.checkpoints_db),
                    check_same_thread=False,
                    timeout=10,
                )
                self._checkpoint_conn.execute("PRAGMA journal_mode=WAL")
                self.checkpointer: Any = SqliteSaver(self._checkpoint_conn)
                self.checkpointer.setup()
            except ImportError:
                self.checkpointer = InMemorySaver()
        else:
            self.checkpointer = InMemorySaver()
        self.agent = build_agent(
            kb=self.kb,
            get_index=self._get_index_internal,
            llm=self.llm,
            mcp_server=self.mcp_server,
            default_equipment_id=self.settings.default_equipment_id,
            checkpointer=self.checkpointer,
            doc_llm=self.doc_llm,
            ops_llm=self.ops_llm,
        )
        self.transcriber: Any = transcriber or SpeechTranscriber(self.settings)
        self.default_document_id: str | None = None

    # ------------------------------------------------------------ auth helpers
    def login(self, username: str, password: str) -> tuple[Principal, str]:
        return self.auth.authenticate(username, password)

    def verify_token(self, token: str) -> Principal:
        return self.auth.verify_token(token)

    def recent_audit(self, limit: int = 20, *, principal: Principal) -> list[dict[str, Any]]:
        principal.require("users:manage")
        return self.auth.recent_audit(limit)

    def list_threads(self, *, principal: Principal, limit: int = 25) -> list[dict[str, Any]]:
        return self.auth.list_user_threads(principal.user_id, limit=limit)

    def get_thread_messages(self, thread_id: str, *, principal: Principal) -> list[dict[str, Any]]:
        self._check_thread_owner(thread_id, principal)
        return self.auth.get_thread_messages(thread_id)

    def delete_thread(self, thread_id: str, *, principal: Principal) -> None:
        self._check_thread_owner(thread_id, principal)
        self.auth.delete_chat_thread(thread_id, principal.user_id)

    def _check_thread_owner(self, thread_id: str, principal: Principal, *, claim: bool = False) -> None:
        owner = self.auth.get_thread_owner(thread_id)
        if owner is None:
            if claim:
                owner = self.auth.claim_thread_owner(thread_id, principal.user_id)
                if owner == principal.user_id:
                    return
            else:
                return
        if owner != principal.user_id:
            self.auth.audit(
                action="thread_access",
                outcome="denied",
                principal=principal,
                correlation_id=thread_id,
                detail="cross_user_thread_blocked",
            )
            raise AuthorizationError("Accès refusé : cette conversation appartient à un autre utilisateur.")

    def _assert_document_access(self, document_id: str, principal: Principal) -> dict[str, Any]:
        principal.require("docs:read")
        record, _ = self.library.read_pdf(document_id)
        if not principal.can_access_groups(record["access_groups"]):
            self.auth.audit(
                action="doc_access",
                outcome="denied",
                principal=principal,
                detail=f"doc={record['source_name']} groups={record['access_groups']}",
            )
            raise AuthorizationError(
                f"Accès refusé au document « {record['source_name']} » (groupes requis : {', '.join(record['access_groups'])})."
            )
        return record

    # -------------------------------------------------------------- documents
    def prepare(self, *, progress: Progress = lambda _m: None) -> DocumentIndex:
        """System startup: register bundled manual (public) and ensure index is ready."""
        pdf_path = self.settings.bundled_pdf
        if pdf_path.exists():
            content = pdf_path.read_bytes()
            digest = file_sha256(content)
            existing = next(
                (d for d in self.library.list_documents() if d["source_name"] == pdf_path.name), None
            )
            if existing is None or existing.get("document_sha256") != digest:
                progress(f"Enregistrement de {pdf_path.name}…")
                existing = self.library.save_pdf(content, pdf_path.name, access_groups=("public",))
            self.default_document_id = existing["document_id"]
        else:
            docs = self.library.list_documents()
            if not docs:
                raise FileNotFoundError(f"Manuel SAN introuvable : {pdf_path}")
            self.default_document_id = docs[0]["document_id"]
        return self.kb.ensure_document(self.default_document_id, progress=progress)

    def _get_index_internal(self, document_id: str, *, progress: Progress = lambda _m: None) -> DocumentIndex:
        return self.kb.ensure_document(document_id, progress=progress)

    def list_documents(self, *, principal: Principal) -> list[dict[str, Any]]:
        principal.require("docs:read")
        return self.library.list_documents(allowed_groups=principal.groups)

    def add_pdf(
        self,
        content: bytes,
        filename: str,
        *,
        principal: Principal,
        access_groups: Iterable[str] = ("public",),
        progress: Progress = lambda _m: None,
    ) -> DocumentIndex:
        principal.require("docs:manage")
        record = self.library.save_pdf(content, filename, access_groups=access_groups)
        index = self.kb.ensure_document(record["document_id"], progress=progress)
        self.auth.audit(
            action="doc_upload",
            outcome="success",
            principal=principal,
            detail=f"doc={record['source_name']} groups={record['access_groups']}",
        )
        return index

    def update_document_access_groups(
        self, document_id: str, access_groups: Iterable[str], *, principal: Principal
    ) -> dict[str, Any]:
        principal.require("docs:manage")
        updated = self.kb.update_access_groups(document_id, access_groups)
        self.auth.audit(
            action="doc_acl_update",
            outcome="success",
            principal=principal,
            detail=f"doc={updated['source_name']} groups={updated['access_groups']}",
        )
        return updated

    def delete_document(self, document_id: str, *, principal: Principal) -> None:
        principal.require("docs:manage")
        record, _ = self.library.read_pdf(document_id)
        self.kb.delete_document(document_id)
        self.auth.audit(
            action="doc_delete",
            outcome="success",
            principal=principal,
            detail=f"doc={record['source_name']}",
        )

    def get_index(
        self, document_id: str, *, principal: Principal, progress: Progress = lambda _m: None
    ) -> DocumentIndex:
        self._assert_document_access(document_id, principal)
        return self.kb.ensure_document(document_id, progress=progress)

    def reindex_document(
        self, document_id: str, *, principal: Principal, progress: Progress = lambda _m: None
    ) -> DocumentIndex:
        principal.require("docs:manage")
        self._assert_document_access(document_id, principal)
        index = self.kb.ensure_document(document_id, progress=progress, force=True)
        self.auth.audit(action="doc_reindex", outcome="success", principal=principal, detail=f"doc={index.name}")
        return index

    def figure_bytes(self, image_path: str | None) -> bytes | None:
        if not image_path:
            return None
        try:
            return self.library.resolve(image_path).read_bytes()
        except (OSError, RuntimeError):
            return None

    # ------------------------------------------------------------------ status
    def status(self, document_id: str | None = None, *, principal: Principal | None = None) -> dict[str, Any]:
        doc_id = document_id or self.default_document_id
        index = self.kb.documents.get(doc_id) if doc_id else None
        if index and principal and not principal.can_access_groups(index.access_groups):
            index = None
        try:
            mcp_tools = list_tools(self.mcp_server)
        except Exception:
            mcp_tools = ["get_equipment_history", "get_open_tickets", "create_ticket"]
        return {
            "ollama": self.llm.health(),
            "model": self.llm.model,
            "vision_model": getattr(self.llm, "vision_model", self.llm.model),
            "speech_model": getattr(self.settings, "whisper_model", "base"),
            "agents": {
                "supervisor": self.llm.model,
                "doc_rag_agent": self.doc_llm.model,
                "ops_itsm_agent": self.ops_llm.model,
            },
            "qdrant_counts": self.store.counts(),
            "mcp_tools": mcp_tools,
            "ticketing_backend": getattr(self.adapter, "source_name", "local_test_adapter"),
            "real_system_connected": bool(getattr(self.adapter, "real_system_connected", False)),
            "checkpointer": type(self.checkpointer).__name__,
            "document": {
                "document_id": index.document_id,
                "name": index.name,
                "stats": index.stats,
                "figures_described": index.figures_described,
                "access_groups": list(index.access_groups),
                "eval_questions": index.eval_questions,
            } if index else None,
        }

    def set_llm_model(self, model_name: str, *, principal: Principal) -> dict[str, Any]:
        """Switch the active Ollama text model live across all agents (preserves VLM for photos)."""
        target = model_name.strip()
        if not target:
            raise ValueError("Nom de modèle vide.")
        health = self.llm.health()
        available = list(health.get("models") or [])
        if available and target not in available:
            # Accept shorthand without ':latest' when Ollama lists '<name>:latest'
            if f"{target}:latest" in available:
                target = f"{target}:latest"
            else:
                raise ValueError(f"Modèle introuvable dans Ollama : {target}")
        prev_model = self.llm.model
        vision_fallback = (
            self.llm.vision_model
            if "ft" in target.lower() and self.llm.vision_model != target
            else None
        )
        seen_llms: set[int] = set()
        for inst in (self.llm, self.doc_llm, self.ops_llm):
            if id(inst) not in seen_llms:
                inst.set_model(target, vision_model=vision_fallback)
                seen_llms.add(id(inst))
        self.auth.audit(
            action="llm.model_switch",
            outcome="success",
            principal=principal,
            detail=f"{prev_model} -> {target} (vision={self.llm.vision_model})",
        )
        return self.status(principal=principal)

    def open_tickets(self, equipment_id: str = "", *, principal: Principal) -> dict[str, Any]:
        principal.require("mcp:read")
        res = call_tool(self.mcp_server, "get_open_tickets", {"equipment_id": equipment_id})
        self.auth.audit(
            action="mcp_open_tickets",
            outcome="success",
            principal=principal,
            detail=f"equipment={equipment_id or 'ALL'} count={len(res.get('items') or [])}",
        )
        return res

    # ------------------------------------------------------------------- agent
    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def pending_approval(self, thread_id: str, *, principal: Principal) -> dict[str, Any] | None:
        self._check_thread_owner(thread_id, principal)
        snapshot = self.agent.get_state(self._config(thread_id))
        if not snapshot or not getattr(snapshot, "tasks", None):
            return None
        for task in snapshot.tasks:
            for intr in getattr(task, "interrupts", ()) or ():
                payload = getattr(intr, "value", None)
                if isinstance(payload, dict) and payload.get("type") == "ticket_approval":
                    return {**payload, "can_approve": principal.has_permission("tickets:approve")}
        return None

    def _format_turn(self, thread_id: str, state: dict[str, Any], principal: Principal) -> dict[str, Any]:
        pending = self.pending_approval(thread_id, principal=principal)
        if pending:
            msg = (
                "Un brouillon de ticket a été préparé. Vérifiez les champs ci-dessous puis approuvez ou refusez."
                if pending.get("can_approve")
                else "Un brouillon de ticket a été préparé. Votre rôle actuel ne permet pas l'approbation finale (`approver` ou `admin` requis)."
            )
            return {
                "status": "awaiting_approval",
                "answer": msg,
                "citations": list(state.get("citations") or []),
                "uncertainties": [],
                "clarification_question": None,
                "evidence_pack": list(pending.get("evidence_pack") or state.get("evidence_pack") or []),
                "trace": list(state.get("trace") or []),
                "intent": state.get("intent", "create_ticket"),
                "pending_approval": pending,
                "ticket_result": None,
            }
        return {
            "status": state.get("status", "insufficient_evidence"),
            "answer": state.get("answer", ""),
            "citations": list(state.get("citations") or []),
            "uncertainties": list(state.get("uncertainties") or []),
            "clarification_question": state.get("clarification_question"),
            "evidence_pack": list(state.get("evidence_pack") or []),
            "trace": list(state.get("trace") or []),
            "intent": state.get("intent", "documentation"),
            "pending_approval": None,
            "ticket_result": state.get("ticket_result"),
        }

    def ask(
        self,
        thread_id: str,
        text: str,
        *,
        principal: Principal,
        document_id: str | None = None,
        photo: bytes | None = None,
    ) -> dict[str, Any]:
        doc_id = document_id or self.default_document_id
        if not doc_id:
            raise RuntimeError("Aucun document actif. Appelez prepare() d'abord.")
        self._assert_document_access(doc_id, principal)
        self._check_thread_owner(thread_id, principal, claim=True)

        if self.pending_approval(thread_id, principal=principal) is not None:
            self.agent.invoke(
                Command(resume={"approved": False, "reason": "Brouillon précédent annulé par un nouveau message."}),
                config=self._config(thread_id),
            )
        turn_input: dict[str, Any] = {
            "document_id": doc_id,
            "user_message": text,
            "photo": photo,
            "actor_role": principal.role,
            "actor_groups": list(principal.groups),
            "agent_plan": [],
            "active_agent": "",
            "handoff_only": False,
            "lc_messages": [],
            "intent": "",
            "search_query": "",
            "next_query": "",
            "should_retry": False,
            "retries": 0,
            "equipment_id": self.settings.default_equipment_id,
            "hits": [],
            "assessment": {},
            "tool_evidence": [],
            "evidence_pack": [],
            "status": "",
            "answer": "",
            "citations": [],
            "uncertainties": [],
            "clarification_question": None,
            "draft": None,
            "ticket_result": None,
            "trace": [],
        }
        state = self.agent.invoke(turn_input, config=self._config(thread_id))
        formatted = self._format_turn(thread_id, state, principal)
        title_hint = (text or "Analyse de photo").strip().splitlines()[0][:72]
        self.auth.save_chat_message(
            thread_id=thread_id,
            user_id=principal.user_id,
            role="user",
            payload={"content": text, "photo": bool(photo)},
            title=title_hint,
            document_id=doc_id,
        )
        self.auth.save_chat_message(
            thread_id=thread_id,
            user_id=principal.user_id,
            role="assistant",
            payload=formatted,
            document_id=doc_id,
        )
        return formatted

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        principal: Principal,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe uploaded audio via local CPU Whisper after verifying docs:read access."""
        principal.require("docs:read")
        res = self.transcriber.transcribe(audio_bytes, language=language)
        self.auth.audit(
            action="speech.transcribe",
            outcome="success",
            principal=principal,
            detail=f"lang={res.get('language')} dur={res.get('duration_s')}s chars={len(res.get('text') or '')}",
        )
        return res

    def ask_audio(
        self,
        thread_id: str,
        audio_bytes: bytes,
        *,
        principal: Principal,
        document_id: str | None = None,
        message: str = "",
        photo: bytes | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe voice audio and run a normal chat turn or resolve a pending HITL approval."""
        stt = self.transcribe_audio(audio_bytes, principal=principal, language=language)
        transcript = str(stt.get("text") or "").strip()
        audio_meta = {
            "transcript": transcript,
            "audio_language": stt.get("language"),
            "audio_duration_s": stt.get("duration_s"),
        }
        if not photo and not message.strip() and self.pending_approval(thread_id, principal=principal) is not None:
            norm_voice = " ".join(
                fold(transcript).replace(".", " ").replace(",", " ").replace("!", " ").split()
            )
            if norm_voice in _VOICE_APPROVE:
                turn = self.resume(thread_id, {"approved": True}, principal=principal)
                return {**turn, **audio_meta}
            if norm_voice in _VOICE_REJECT:
                turn = self.resume(
                    thread_id,
                    {"approved": False, "reason": "Création du ticket refusée par message vocal."},
                    principal=principal,
                )
                return {**turn, **audio_meta}

        combined = f"{message.strip()}\n{transcript}".strip() if message.strip() else transcript
        turn = self.ask(thread_id, combined, principal=principal, document_id=document_id, photo=photo)
        return {**turn, **audio_meta}

    def resume(self, thread_id: str, decision: dict[str, Any], *, principal: Principal) -> dict[str, Any]:
        """Resume a pending ticket-approval interrupt with verified RBAC identity."""
        self._check_thread_owner(thread_id, principal)
        pending = self.pending_approval(thread_id, principal=principal)
        if pending is None:
            raise ValueError("Aucun brouillon de ticket en attente d'approbation.")

        payload = dict(decision)
        if payload.get("approved"):
            try:
                principal.require("tickets:approve")
            except AuthorizationError:
                self.auth.audit(
                    action="ticket_approve",
                    outcome="denied",
                    principal=principal,
                    correlation_id=thread_id,
                    detail="insufficient_role_for_approval",
                )
                raise
            draft = payload.get("draft") or pending.get("draft")
            if not draft:
                raise ValueError("Aucun brouillon de ticket en attente d'approbation.")
            # Bind approver strictly to the verified Principal (never trust UI-supplied names).
            verified_approver = f"{principal.username} ({principal.role})"
            payload["approval_token"] = self.adapter.approve_draft(
                equipment_id=draft["equipment_id"],
                title=draft["title"],
                description=draft["description"],
                idempotency_key=draft["idempotency_key"],
                approved_by=verified_approver,
            )
            payload["draft"] = draft
            payload["approved_by"] = verified_approver
            self.auth.audit(
                action="ticket_approve",
                outcome="approved",
                principal=principal,
                correlation_id=thread_id,
                detail=f"equipment={draft['equipment_id']} title={draft['title'][:60]}",
            )
        else:
            principal.require("tickets:draft")
            self.auth.audit(
                action="ticket_reject",
                outcome="rejected",
                principal=principal,
                correlation_id=thread_id,
                detail=str(payload.get("reason") or "rejected"),
            )
        state = self.agent.invoke(Command(resume=payload), config=self._config(thread_id))
        formatted = self._format_turn(thread_id, state, principal)
        self.auth.save_chat_message(
            thread_id=thread_id,
            user_id=principal.user_id,
            role="assistant",
            payload=formatted,
        )
        return formatted

    def close(self) -> None:
        self.store.close()
        if self._checkpoint_conn is not None:
            self._checkpoint_conn.close()
            self._checkpoint_conn = None
        close_adapter = getattr(self.adapter, "close", None)
        if callable(close_adapter):
            close_adapter()
