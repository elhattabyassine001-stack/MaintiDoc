"""MaintiDoc — chat-first multimodal SAN maintenance assistant (Streamlit UI)."""

from __future__ import annotations

import re
import uuid
from typing import Any

import streamlit as st

from maintidoc.api_client import MaintiDocAPIClient
from maintidoc.config import Settings
from maintidoc.security import AuthenticationError, AuthorizationError, DEMO_ACCOUNTS, Principal
from maintidoc.service import MaintiDocService
from ui.styles import (
    inject_styles,
    render_active_thread_pill,
    render_bottom_spacer,
    render_chat_subtitle,
    render_copy_icon_button,
    render_empty_hero,
    render_error_card,
    render_source_card_body,
    render_sources_heading,
    render_user_badge,
)

st.set_page_config(page_title="MaintiDoc", layout="wide")

STATUS_BADGES: dict[str, tuple[str, str]] = {
    "answered": ("Réponse sourcée", "green"),
    "needs_clarification": ("Clarification requise", "orange"),
    "insufficient_evidence": ("Preuves insuffisantes", "gray"),
    "awaiting_approval": ("Validation humaine requise", "blue"),
    "ticket_created": ("Ticket créé", "green"),
    "ticket_rejected": ("Brouillon annulé", "gray"),
    "error": ("Accès / Erreur", "red"),
}

_TAG_RE = re.compile(r"\[([EH]\d+)\]")


@st.cache_resource(show_spinner="Initialisation de MaintiDoc…")
def get_service() -> MaintiDocService | MaintiDocAPIClient:
    settings = Settings()
    if settings.api_url:
        return MaintiDocAPIClient(settings.api_url)
    return MaintiDocService(settings)


def _short_citation_label(item: dict[str, Any]) -> str:
    """Formate une citation inline compacte renvoyant vers les cartes de sources."""
    tag = item.get("tag", "")
    if item.get("kind") == "mcp_tool":
        src = "GLPI" if item.get("source") == "glpi" else "MCP"
        return f"{tag} · {src}" if tag else src
    page = item.get("page")
    ev_id = str(item.get("id") or "")
    if ev_id.startswith("FIG-"):
        return f"{tag} · {ev_id}, p. {page}" if page else f"{tag} · {ev_id}"
    if page:
        return f"{tag} · p. {page}" if tag else f"p. {page}"
    return item.get("label") or ev_id or tag


_GROUPED_TAG_RE = re.compile(r"\[((?:[EH]\d+)(?:\s*[,;/]\s*[EH]\d+)+)\]", re.IGNORECASE)
_TAG_RUN_RE = re.compile(r"(?:\[[EH]\d+\]\s*)+")
_TABLE_SEP_RE = re.compile(r"\|\s*:?-{2,}:?\s*\|")


def _fix_inline_markdown_tables(text: str) -> str:
    """Ensure Markdown tables always have a blank line before the header row and newlines between rows."""
    raw_lines = text.splitlines()
    # Pass 1: if prose is glued onto the start of a table header row right before '|---|---|', split them.
    lines: list[str] = []
    for idx, line in enumerate(raw_lines):
        next_line = raw_lines[idx + 1] if idx + 1 < len(raw_lines) else ""
        if (
            "|" in line
            and not line.lstrip().startswith("|")
            and _TABLE_SEP_RE.match(next_line.lstrip())
        ):
            first_pipe = line.find("|")
            prefix = line[:first_pipe].rstrip()
            header = line[first_pipe:].strip()
            if prefix:
                lines.append(prefix)
                lines.append("")
            lines.append(header)
        else:
            lines.append(line)

    # Pass 2: handle tables completely flattened onto a single line ('| H1 | H2 | |---|---| | ... |').
    fixed_lines: list[str] = []
    for line in lines:
        if not _TABLE_SEP_RE.search(line) or (
            line.lstrip().startswith("|") and "| |" not in line and not re.search(r"\|\s+\|", line)
        ):
            fixed_lines.append(line)
            continue
        first_pipe = line.find("|")
        prefix = line[:first_pipe].rstrip()
        table_and_after = line[first_pipe:]
        split_rows = re.sub(r"\|\s+\|", "|\n|", table_and_after)
        rows = split_rows.splitlines()
        if rows:
            last = rows[-1]
            last_pipe = last.rfind("|")
            if last_pipe != -1 and last[last_pipe + 1 :].strip():
                rows[-1] = last[: last_pipe + 1].rstrip()
                suffix = last[last_pipe + 1 :].strip()
            else:
                suffix = ""
        else:
            suffix = ""
        block = "\n".join(r.strip() for r in rows if r.strip())
        parts = [p for p in (prefix, block, suffix) if p]
        fixed_lines.append("\n\n".join(parts))
    return "\n".join(fixed_lines)


def format_answer_with_labels(answer: str, evidence_pack: list[dict[str, Any]]) -> str:
    by_tag = {item["tag"]: _short_citation_label(item) for item in evidence_pack}
    # Normalize range tags like [E1-E4] and decorated tags like [E4 · p. 63] / [E2 · FIG-25, p. 21]
    normalized = re.sub(
        r"\[([EH])(\d+)\s*[-–]\s*\1(\d+)\]",
        lambda m: " ".join(
            f"[{m.group(1).upper()}{i}]"
            for i in range(int(m.group(2)), min(int(m.group(3)), int(m.group(2)) + 12) + 1)
        ),
        answer or "",
        flags=re.IGNORECASE,
    )
    normalized = re.sub(
        r"\[([EH]\d+)\s*[·,:\-][^\]]+\]",
        lambda m: f"[{m.group(1).upper()}]",
        normalized,
        flags=re.IGNORECASE,
    )
    expanded = _GROUPED_TAG_RE.sub(
        lambda m: " ".join(f"[{p.upper()}]" for p in re.findall(r"[EH]\d+", m.group(1), flags=re.IGNORECASE)),
        normalized,
    )

    def replace_run(match: re.Match[str]) -> str:
        tags = _TAG_RE.findall(match.group(0))
        seen: list[str] = []
        for tag in tags:
            label = by_tag.get(tag)
            token = f"**[{label}]**" if label else f"[{tag}]"
            if token not in seen:
                seen.append(token)
        trailing = " " if match.group(0).endswith(" ") else ""
        return " ".join(seen) + trailing

    return _fix_inline_markdown_tables(_TAG_RUN_RE.sub(replace_run, expanded))


def render_status_badge(status: str) -> None:
    label, color = STATUS_BADGES.get(status, (status or "Statut", "gray"))
    st.badge(label, color=color)


def _source_kind_label(item: dict[str, Any]) -> str:
    kind = item.get("kind", "")
    if kind == "figure":
        return "Schéma"
    if kind in {"table", "table_row"}:
        return "Tableau"
    if kind == "mcp_tool":
        return "GLPI" if item.get("source") == "glpi" else "MCP local"
    return "Texte"


def _clean_excerpt(content: str, limit: int = 160) -> str:
    cleaned = re.sub(r"[#*`>|]+", " ", content or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"


def render_proofs(service: MaintiDocService, evidence_pack: list[dict[str, Any]], citations: list[str]) -> None:
    if not evidence_pack:
        return
    cited_set = set(citations)
    cited = [item for item in evidence_pack if item["tag"] in cited_set]
    others = [item for item in evidence_pack if item["tag"] not in cited_set]

    if cited:
        render_sources_heading(len(cited))
        cols_per_row = min(len(cited), 2)
        for row_start in range(0, len(cited), cols_per_row):
            row_items = cited[row_start : row_start + cols_per_row]
            cols = st.columns(cols_per_row, gap="small")
            for col, item in zip(cols, row_items):
                with col:
                    with st.container(border=True):
                        page = item.get("page")
                        page_badge = f"p. {page}" if page else ("GLPI" if item.get("source") == "glpi" else "MCP")
                        is_fig = item.get("kind") == "figure" and bool(item.get("image_path"))
                        img_bytes = service.figure_bytes(item["image_path"]) if is_fig else None
                        excerpt = "" if img_bytes else _clean_excerpt(item.get("content", ""))
                        render_source_card_body(
                            tag=item["tag"],
                            kind_label=_source_kind_label(item),
                            page_badge=page_badge,
                            title=item.get("label") or item.get("id", ""),
                            excerpt=excerpt,
                        )
                        if img_bytes:
                            st.image(img_bytes, use_container_width=True)
                        with st.popover("Voir l'extrait", use_container_width=True):
                            st.markdown(f"**[{item['tag']}] {item.get('label') or item.get('id', '')}** ({page_badge})")
                            if img_bytes:
                                st.image(img_bytes, caption=item.get("label") or item.get("id", ""), use_container_width=True)
                            st.markdown(item.get("content", ""))

    if others:
        with st.expander(f"Autres passages consultés ({len(others)})", expanded=False):
            for item in others:
                label = item.get("label") or item.get("id", "")
                page = item.get("page")
                page_txt = f" · p. {page}" if page and "(p." not in label else ""
                st.markdown(f"**[{item['tag']}] {label}{page_txt}** — *{_source_kind_label(item)}*")
                if item.get("kind") == "figure" and item.get("image_path"):
                    img_bytes = service.figure_bytes(item["image_path"])
                    if img_bytes:
                        st.image(img_bytes, width=320)
                st.caption(_clean_excerpt(item.get("content", ""), limit=360))
                st.divider()


_AGENT_LABELS: dict[str, str] = {
    "supervisor": "Superviseur",
    "doc_rag_agent": "Agent Doc & Vision",
    "ops_itsm_agent": "Agent ITSM / MCP",
}


def render_trace(trace: list[dict[str, str]]) -> None:
    if not trace:
        return
    with st.expander("Trace multi-agents", expanded=False):
        for idx, entry in enumerate(trace, 1):
            agent_key = entry.get("agent")
            step = entry.get("step", "?")
            detail = entry.get("detail", "")
            if agent_key:
                badge = _AGENT_LABELS.get(agent_key, agent_key)
                st.markdown(f"`{idx}. [{badge}] {step}` — {detail}")
            else:
                st.markdown(f"`{idx}. {step}` — {detail}")


def _describe_error(exc: Exception) -> dict[str, str]:
    """Traduit une exception technique en message d'erreur clair et exploitable en français."""
    raw = f"{type(exc).__name__}: {exc}"
    low = raw.lower()
    if isinstance(exc, AuthorizationError):
        return {
            "title": "Accès refusé (permissions insuffisantes)",
            "message": str(exc),
            "hint": "Connectez-vous avec un compte disposant du rôle requis (technician, approver ou admin).",
            "technical": "",
        }
    if isinstance(exc, AuthenticationError):
        return {
            "title": "Authentification requise",
            "message": str(exc),
            "hint": "Reconnectez-vous avec vos identifiants MaintiDoc.",
            "technical": "",
        }
    if "alreadylocked" in low or ("lock" in low and "qdrant" in low):
        return {
            "title": "Index vectoriel Qdrant déjà utilisé",
            "message": "Une autre instance locale de MaintiDoc verrouille actuellement l'index Qdrant.",
            "hint": "Fermez l'autre fenêtre ou processus Streamlit/CLI, ou passez en mode API FastAPI, puis rechargez.",
            "technical": raw,
        }
    if any(tok in low for tok in ("connecterror", "connectionerror", "refused", "timeout", "timed out", "11434")):
        return {
            "title": "Service temporairement inaccessible",
            "message": "Impossible de joindre le serveur API ou Ollama dans le délai imparti.",
            "hint": "Vérifiez qu'Ollama et le backend API sont démarrés, puis cliquez sur « Réessayer ».",
            "technical": raw,
        }
    return {
        "title": "Une erreur est survenue",
        "message": str(exc) or "Le traitement de la demande a échoué de manière inattendue.",
        "hint": "Réessayez l'opération ou consultez les détails techniques ci-dessous.",
        "technical": raw,
    }


def _suggested_starters(doc_name: str) -> list[tuple[str, str]]:
    """Retourne les chips de suggestions adaptés au manuel actif."""
    if "me5" in doc_name.casefold():
        return [
            ("Voyant orange OPS — diagnostic", "Le voyant orange de panne de module sur le panneau OPS est allumé : quelle est la cause ?"),
            ("Événement 551 — bloc d'alimentation", "Que signifie l'événement 551 et quelles actions sont recommandées ?"),
            ("Retrait contrôleur 2U — sécurité", "Quelles précautions et quel délai respecter lors du retrait d'un module de contrôleur 2U ?"),
            ("Historique équipement ME5024-01", "Quel est l'historique d'interventions de ME5024-01 ?"),
            ("Préparer un ticket ME5024-01 (HITL)", "Prépare un ticket pour l'événement 551 (panne PSU) sur ME5024-01"),
            ("Capacités ME5012 / ME5024 / ME5084", "Combien de disques les boîtiers ME5012, ME5024 et ME5084 peuvent-ils contenir ?"),
        ]
    return [
        ("Voyant orange — clarification", "Le voyant orange est allumé : quelle est la cause ?"),
        ("Tableau des alarmes voyant orange", "Construis un tableau qui décrit les codes d'alarme avec le voyant orange."),
        ("Historique SAN-LAB-2000", "Quel est l'historique d'interventions de SAN-LAB-2000 ?"),
        ("Préparer un ticket AL-01 (HITL)", "Prépare un ticket pour l'alerte AL-01 sur Fabric A"),
    ]


def render_assistant_message(
    service: MaintiDocService,
    msg: dict[str, Any],
    *,
    msg_idx: int = 0,
    can_retry: bool = False,
) -> None:
    status = msg.get("status", "answered")
    err_info = msg.get("error_info")
    if status == "error" and isinstance(err_info, dict):
        render_status_badge(status)
        render_error_card(
            err_info.get("title", "Erreur"),
            err_info.get("message", msg.get("answer", "")),
            hint=err_info.get("hint", ""),
            technical_detail=err_info.get("technical", ""),
        )
        if can_retry and msg.get("retry_prompt"):
            if st.button("↻ Réessayer", key=f"retry_msg_{msg_idx}"):
                st.session_state["queued_prompt"] = msg["retry_prompt"]
                st.rerun()
        render_trace(msg.get("trace") or [])
        return

    if status == "error" and msg.get("answer"):
        render_status_badge(status)
        render_error_card(
            "Opération bloquée ou refusée",
            msg["answer"],
            hint="Vérifiez vos permissions ou les paramètres demandés.",
        )
        render_trace(msg.get("trace") or [])
        return

    formatted = format_answer_with_labels(msg.get("answer", ""), msg.get("evidence_pack") or [])
    if formatted:
        hdr_badge, hdr_copy = st.columns([9.4, 0.6], gap="small", vertical_alignment="center")
        with hdr_badge:
            if status:
                render_status_badge(status)
        with hdr_copy:
            render_copy_icon_button(formatted)
        st.markdown(formatted)
    elif status:
        render_status_badge(status)

    clarification = msg.get("clarification_question")
    if status == "needs_clarification" and clarification and clarification.strip() not in (msg.get("answer") or ""):
        st.info(f"**Information demandée :** {clarification}")
    for note in msg.get("uncertainties") or []:
        st.warning(note)

    render_proofs(service, msg.get("evidence_pack") or [], msg.get("citations") or [])
    render_trace(msg.get("trace") or [])


def render_login(service: MaintiDocService) -> None:
    st.title("MaintiDoc · Connexion")
    st.caption("Authentification locale (Argon2id + JWT) et contrôle d'accès par rôle (RBAC) et groupes documentaires.")
    _, col, _ = st.columns([1, 2, 1])
    with col:
        with st.form("login_form"):
            username = st.text_input("Nom d'utilisateur", placeholder="ex. approver")
            password = st.text_input("Mot de passe", type="password")
            submitted = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
            if submitted:
                try:
                    _principal, token = service.login(username, password)
                    st.session_state["auth_token"] = token
                    st.session_state["thread_id"] = uuid.uuid4().hex
                    st.session_state["messages"] = []
                    st.session_state.pop("document_id", None)
                    st.rerun()
                except AuthenticationError as exc:
                    st.error(str(exc))

        if service.settings.auto_seed_demo_users:
            with st.expander("Comptes locaux de démonstration", expanded=False):
                lines = [
                    "| Utilisateur | Mot de passe | Rôle | Groupes d'accès |",
                    "|---|---|---|---|",
                ]
                for u, pw, role, groups in DEMO_ACCOUNTS:
                    lines.append(f"| `{u}` | `{pw}` | `{role}` | `{', '.join(groups)}` |")
                st.markdown("\n".join(lines))
                st.caption("Créés localement via `MAINTIDOC_AUTO_SEED_DEMO=1` (désactiver en production).")


def submit_turn(
    service: MaintiDocService,
    principal: Principal,
    thread_id: str,
    doc_id: str,
    text: str,
    photo: bytes | None = None,
    audio: bytes | None = None,
) -> None:
    user_entry: dict[str, Any] = {"role": "user", "content": text, "photo": photo, "audio": audio}
    st.session_state["messages"].append(user_entry)
    with st.chat_message("user", avatar=":material/person:"):
        if photo:
            st.image(photo, width=320, caption="Image jointe")
        if audio:
            st.audio(audio)
        if text:
            st.markdown(text)

    with st.chat_message("assistant", avatar=":material/dns:"):
        with st.status("Traitement de votre demande…", expanded=False) as status_box:
            if audio:
                st.write("1. Transcription vocale locale (Whisper CPU)…")
            else:
                st.write("1. Vérification des accès documentaires et du contexte de conversation…")
            if photo:
                st.write("2. Recherche multimodale (texte, tableaux, CLIP visuel) et analyse VLM…")
            else:
                st.write("2. Recherche hybride (Qdrant + BM25 + références) et génération sourcée…")
            try:
                if audio:
                    result = service.ask_audio(
                        thread_id,
                        audio,
                        principal=principal,
                        document_id=doc_id,
                        message=text,
                        photo=photo,
                    )
                    transcript = (result.get("transcript") or "").strip()
                    if transcript:
                        user_entry["content"] = f"{text}\n\n🎤 *{transcript}*".strip() if text else f"🎤 *{transcript}*"
                        st.write(f"Transcription : « {transcript} »")
                else:
                    result = service.ask(thread_id, text, principal=principal, document_id=doc_id, photo=photo)
                trace_steps = result.get("trace") or []
                evidence_n = len(result.get("evidence_pack") or [])
                st.write(f"3. Validation des citations terminée ({evidence_n} preuve(s) consultée(s), {len(trace_steps)} étape(s)).")
                status_box.update(label="Réponse générée", state="complete", expanded=False)
            except Exception as exc:
                err_info = _describe_error(exc)
                status_box.update(label=err_info["title"], state="error", expanded=False)
                result = {
                    "status": "error",
                    "answer": err_info["message"],
                    "error_info": err_info,
                    "retry_prompt": text if not isinstance(exc, (AuthorizationError, AuthenticationError)) else None,
                    "citations": [],
                    "uncertainties": [],
                    "clarification_question": None,
                    "evidence_pack": [],
                    "trace": [{"step": "error", "detail": f"{type(exc).__name__}: {exc}"}],
                }
    st.session_state["messages"].append({"role": "assistant", **result})


def main() -> None:
    inject_styles()
    try:
        service = get_service()
    except Exception as exc:
        err = _describe_error(exc)
        render_error_card(err["title"], err["message"], hint=err["hint"], technical_detail=err["technical"])
        st.stop()

    # 1. Authentication gate
    token = st.session_state.get("auth_token")
    principal: Principal | None = None
    if token:
        try:
            principal = service.verify_token(token)
        except AuthenticationError as exc:
            st.session_state.pop("auth_token", None)
            st.warning(str(exc))
    if principal is None:
        render_login(service)
        st.stop()

    # 2. Ensure bundled manual is prepared
    if "prepared" not in st.session_state:
        status_box = st.status("Préparation de la documentation…", expanded=True)
        try:
            default_index = service.prepare(progress=lambda msg: status_box.write(msg))
            st.session_state["prepared"] = True
            status_box.update(label=f"Manuel prêt : {default_index.name}", state="complete", expanded=False)
        except Exception as exc:
            status_box.update(label="Échec de la préparation", state="error")
            err = _describe_error(exc)
            render_error_card(err["title"], err["message"], hint=err["hint"], technical_detail=err["technical"])
            st.stop()

    authorized_docs = service.list_documents(principal=principal)
    if not authorized_docs:
        st.warning(
            f"Aucun document n'est accessible pour vos groupes (`{', '.join(principal.groups)}`). "
            "Demandez à un administrateur de vous attribuer l'accès."
        )
        if st.button("Se déconnecter"):
            st.session_state.clear()
            st.rerun()
        st.stop()

    st.session_state.setdefault("thread_id", uuid.uuid4().hex)
    st.session_state.setdefault("messages", [])
    auth_doc_ids = [d["document_id"] for d in authorized_docs]
    if st.session_state.get("document_id") not in auth_doc_ids:
        st.session_state["document_id"] = (
            service.default_document_id if service.default_document_id in auth_doc_ids else auth_doc_ids[0]
        )

    thread_id: str = st.session_state["thread_id"]
    active_doc_id: str = st.session_state["document_id"]
    active_index = service.get_index(active_doc_id, principal=principal)
    sys_status = service.status(active_doc_id, principal=principal)

    # ----------------------------------------------------------------- Sidebar
    backend_name = sys_status.get("ticketing_backend", "local_test_adapter")
    is_glpi = bool(sys_status.get("real_system_connected"))
    backend_label = "GLPI" if is_glpi else "MCP local"

    with st.sidebar:
        st.header("MaintiDoc")
        render_user_badge(principal.username, principal.role, principal.groups)

        col_new, col_out = st.columns(2)
        with col_new:
            if st.button("+ Nouveau chat", type="primary", use_container_width=True):
                st.session_state["thread_id"] = uuid.uuid4().hex
                st.session_state["messages"] = []
                st.rerun()
        with col_out:
            if st.button("Déconnexion", use_container_width=True):
                st.session_state.pop("auth_token", None)
                st.session_state["messages"] = []
                st.session_state["thread_id"] = uuid.uuid4().hex
                st.session_state.pop("document_id", None)
                st.rerun()

        # Quick manual switcher directly accessible
        if len(authorized_docs) > 1:
            chosen = st.selectbox(
                "Manuel actif",
                auth_doc_ids,
                index=auth_doc_ids.index(active_doc_id),
                format_func=lambda did: next(
                    f"{d['source_name']} ({', '.join(d['access_groups'])})"
                    for d in authorized_docs
                    if d["document_id"] == did
                ),
            )
            if chosen != active_doc_id:
                st.session_state["document_id"] = chosen
                st.rerun()
        else:
            st.caption(f"Manuel actif : **{active_index.name}**")

        # Persistent per-user conversation history (soft active pill + usable delete button)
        try:
            saved_threads = service.list_threads(principal=principal, limit=15)
        except Exception:
            saved_threads = []
        with st.expander(f"Conversations ({len(saved_threads)})", expanded=bool(saved_threads)):
            if not saved_threads:
                st.caption("Aucune conversation enregistrée pour le moment.")
            for item in saved_threads:
                tid = item["thread_id"]
                is_current = tid == thread_id
                title = item.get("title") or "Conversation"
                short_title = title if len(title) <= 28 else title[:27] + "…"
                c_open, c_del = st.columns([4.2, 1.1], vertical_alignment="center")
                with c_open:
                    if is_current:
                        render_active_thread_pill(short_title)
                    elif st.button(short_title, key=f"hist_open_{tid}", use_container_width=True):
                        st.session_state["thread_id"] = tid
                        st.session_state["messages"] = service.get_thread_messages(tid, principal=principal)
                        if item.get("document_id") in auth_doc_ids:
                            st.session_state["document_id"] = item["document_id"]
                        st.rerun()
                with c_del:
                    if st.button("×", key=f"hist_del_{tid}", help="Supprimer cette conversation", use_container_width=True):
                        service.delete_thread(tid, principal=principal)
                        if is_current:
                            st.session_state["thread_id"] = uuid.uuid4().hex
                            st.session_state["messages"] = []
                        st.rerun()

        # Optional manual benchmark questions (SAN pedagogical manual)
        eval_qs = active_index.eval_questions or []
        if eval_qs:
            with st.expander(f"Questions du manuel (Q01–Q{len(eval_qs):02d})", expanded=False):
                for q in eval_qs:
                    if st.button(f"{q['id']} · {q['question']}", key=f"eval_{q['id']}", use_container_width=True):
                        st.session_state["queued_prompt"] = q["question"]
                        st.rerun()

        # Open tickets (collapsed by default)
        with st.expander(f"Tickets ouverts ({backend_label})", expanded=False):
            if not principal.has_permission("mcp:read"):
                st.caption("Réservé aux rôles `technician`, `approver` ou `admin`.")
            else:
                st.caption(
                    f"Connecté à GLPI (`{backend_name}`) — lecture seule."
                    if is_glpi
                    else "Adaptateur local SQLite fictif — lecture seule."
                )
                try:
                    tickets_res = service.open_tickets(principal=principal)
                    items = tickets_res.get("items") or []
                    if not items:
                        st.write("Aucun ticket ouvert.")
                    for t in items:
                        st.markdown(f"- **`{t['ticket_id']}`** ({t['equipment_id']}) — {t['title']}")
                except Exception as exc:
                    st.error(f"Lecture MCP impossible : {exc}")

        # Consolidated collapsible Système panel (Ollama + doc stats + Qdrant + backend)
        ollama_info = sys_status["ollama"]
        if ollama_info.get("reachable") and ollama_info.get("model_present"):
            sys_label = "Système · Prêt"
        elif ollama_info.get("reachable"):
            sys_label = "Système · Modèle absent"
        else:
            sys_label = "Système · Hors ligne"

        with st.expander(sys_label, expanded=False):
            if ollama_info.get("reachable") and ollama_info.get("model_present"):
                st.success(f"Ollama prêt · `{sys_status['model']}`")
            elif ollama_info.get("reachable"):
                st.warning(f"Modèle absent : `{sys_status['model']}` (`ollama pull {sys_status['model']}`)")
            else:
                st.error(f"Ollama hors ligne ({ollama_info.get('error', 'inaccessible')})")

            installed_models = list(ollama_info.get("models") or [])
            if installed_models:
                current_model = sys_status["model"]
                if current_model not in installed_models:
                    installed_models.insert(0, current_model)
                model_labels = {
                    m: (
                        f"{m} (RAFT 4B)"
                        if "ft" in m.lower()
                        else f"{m} (Base 9B VLM)"
                        if m.startswith("qwen3.5")
                        else m
                    )
                    for m in installed_models
                }
                chosen_model = st.selectbox(
                    "Modèle actif",
                    options=installed_models,
                    index=installed_models.index(current_model),
                    format_func=lambda m: model_labels.get(m, m),
                    key="active_llm_model_select",
                )
                if chosen_model != current_model:
                    try:
                        service.set_llm_model(chosen_model, principal=principal)
                        st.toast(f"Modèle basculé vers {chosen_model}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Changement impossible : {exc}")
                vision_m = sys_status.get("vision_model") or current_model
                if vision_m != current_model:
                    st.caption(f"Vision (photos) : `{vision_m}`")

            doc_info = sys_status.get("document") or {}
            stats = doc_info.get("stats") or {}
            q_counts = sys_status.get("qdrant_counts") or {}
            st.caption(
                f"**{active_index.name}** (`{', '.join(active_index.access_groups)}`)  \n"
                f"{stats.get('text', 0)} textes · {stats.get('table', 0)} tableaux ({stats.get('table_row', 0)} lignes) · "
                f"{stats.get('figure', 0)} figures ({'VLM' if active_index.figures_described else 'brutes'})  \n"
                f"Qdrant : {q_counts.get('maintidoc_text', 0)} texte · {q_counts.get('maintidoc_visual', 0)} image  \n"
                f"Tickets : `{backend_name}` · Mémoire : `{sys_status.get('checkpointer', 'local')}`"
            )

        # Consolidated Administration section (admin-only)
        if principal.has_permission("docs:manage") or principal.has_permission("users:manage"):
            with st.expander("Administration", expanded=False):
                if principal.has_permission("docs:manage"):
                    st.markdown("**Documents & ACL**")
                    upload = st.file_uploader("Ajouter un manuel PDF", type=["pdf"])
                    groups_str = st.text_input("Groupes d'accès (séparés par virgule)", value="public", key="upload_groups")
                    if upload is not None and st.button("Indexer le PDF importé", use_container_width=True):
                        groups = [g.strip() for g in groups_str.split(",") if g.strip()]
                        with st.status(f"Indexation de {upload.name}…", expanded=True) as box:
                            try:
                                new_idx = service.add_pdf(
                                    upload.getvalue(), upload.name, principal=principal, access_groups=groups, progress=box.write
                                )
                                st.session_state["document_id"] = new_idx.document_id
                                box.update(label="Indexation terminée", state="complete")
                                st.rerun()
                            except Exception as exc:
                                box.update(label="Échec", state="error")
                                st.error(f"Import impossible : {exc}")

                    acl_edit = st.text_input(
                        "Groupes du manuel actif",
                        value=", ".join(active_index.access_groups),
                        key="edit_acl_groups",
                    )
                    if st.button("Mettre à jour les ACL", use_container_width=True):
                        try:
                            new_groups = [g.strip() for g in acl_edit.split(",") if g.strip()]
                            service.update_document_access_groups(active_doc_id, new_groups, principal=principal)
                            st.success("ACL mises à jour.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Mise à jour ACL impossible : {exc}")

                    if st.button("Réindexer le manuel actif", use_container_width=True):
                        with st.status("Réindexation en cours…", expanded=True) as box:
                            service.reindex_document(active_doc_id, principal=principal, progress=box.write)
                            box.update(label="Réindexation terminée", state="complete")
                            st.rerun()

                    if active_doc_id != service.default_document_id:
                        if st.button("Supprimer ce document", type="secondary", use_container_width=True):
                            service.delete_document(active_doc_id, principal=principal)
                            st.session_state["document_id"] = service.default_document_id
                            st.rerun()

                if principal.has_permission("users:manage"):
                    st.divider()
                    st.markdown("**Journal d'audit sécurité**")
                    entries = service.recent_audit(12, principal=principal)
                    for row in entries:
                        st.caption(
                            f"`{row['occurred_at'][11:19]}` **{row['action']}** ({row['outcome']}) · "
                            f"`{row['actor_username'] or '-'}` ({row['actor_role'] or '-'}) — {row['detail']}"
                        )

    # --------------------------------------------------------------- Main Chat
    hdr_title, hdr_about = st.columns([3.8, 1.4], vertical_alignment="bottom")
    with hdr_title:
        st.title("MaintiDoc")
        render_chat_subtitle(
            "Assistant documentaire multimodal de maintenance — réponses sourcées et tickets validés."
        )
    with hdr_about:
        with st.popover("À propos", use_container_width=True):
            st.markdown("**Architecture & garde-fous**")
            st.markdown(
                f"- **RAG hybride filtré par ACL :** Qdrant (`BGE-M3` + `CLIP`), BM25 et références exactes.\n"
                f"- **Orchestration :** agent LangGraph (`{sys_status.get('model', 'qwen3.5:latest')}`) avec mémoire `{sys_status.get('checkpointer', 'SqliteSaver')}`.\n"
                f"- **Ticketing MCP ({backend_label}) :** lecture et brouillons soumis à RBAC + validation humaine explicite.\n"
                f"- **Périmètre sécurité :** assistant strictement documentaire, aucune action directe sur le matériel réel."
            )

    if not st.session_state["messages"]:
        render_empty_hero(active_index.name, active_index.access_groups)
        starters = _suggested_starters(active_index.name)
        cols = st.columns(2)
        for idx_s, (chip_label, chip_prompt) in enumerate(starters):
            with cols[idx_s % 2]:
                if st.button(chip_label, key=f"starter_{idx_s}", use_container_width=True):
                    st.session_state["queued_prompt"] = chip_prompt
                    st.rerun()

    total_msgs = len(st.session_state["messages"])
    for idx_m, msg in enumerate(st.session_state["messages"]):
        avatar = ":material/person:" if msg["role"] == "user" else ":material/dns:"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "user":
                if msg.get("photo"):
                    st.image(msg["photo"], width=320, caption="Image jointe")
                elif msg.get("has_photo"):
                    st.caption("Photo jointe (archivée)")
                if msg.get("audio"):
                    st.audio(msg["audio"])
                if msg.get("content"):
                    st.markdown(msg["content"])
            else:
                render_assistant_message(
                    service,
                    msg,
                    msg_idx=idx_m,
                    can_retry=(idx_m == total_msgs - 1),
                )

    # Inline human-in-the-loop ticket approval card (LangGraph interrupt)
    try:
        pending = service.pending_approval(thread_id, principal=principal)
    except AuthorizationError:
        pending = None

    if pending:
        draft = pending.get("draft") or {}
        can_approve = bool(pending.get("can_approve"))
        with st.container(border=True):
            st.subheader("Validation humaine requise — Brouillon de ticket")
            st.caption(
                (
                    "Système ITSM GLPI (`glpi`)"
                    if is_glpi
                    else "Adaptateur local fictif (`local_test_adapter`)"
                )
                + f" · Approbateur vérifié : **{principal.username} ({principal.role})**"
            )
            eq_val = st.text_input(
                "Identifiant équipement",
                value=draft.get("equipment_id", service.settings.default_equipment_id),
                key="hitl_eq",
            )
            title_val = st.text_input("Titre du ticket", value=draft.get("title", ""), max_chars=120, key="hitl_title")
            desc_val = st.text_area("Description", value=draft.get("description", ""), height=140, key="hitl_desc")
            if not can_approve:
                st.warning(
                    f"Votre rôle (`{principal.role}`) permet de préparer un brouillon, mais un rôle `approver` ou "
                    "`admin` est requis pour valider la création effective du ticket."
                )
            col_ok, col_cancel = st.columns(2)
            with col_ok:
                if st.button(
                    "Approuver et créer",
                    type="primary",
                    use_container_width=True,
                    disabled=not can_approve,
                    key="hitl_approve",
                ):
                    edited_draft = {
                        "equipment_id": eq_val.strip(),
                        "title": title_val.strip(),
                        "description": desc_val.strip(),
                        "idempotency_key": draft.get("idempotency_key", uuid.uuid4().hex),
                    }
                    try:
                        outcome = service.resume(
                            thread_id,
                            {"approved": True, "draft": edited_draft},
                            principal=principal,
                        )
                        st.session_state["messages"].append({"role": "assistant", **outcome})
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Impossible d'approuver le brouillon : {exc}")
            with col_cancel:
                if st.button("Refuser", use_container_width=True, key="hitl_reject"):
                    outcome = service.resume(
                        thread_id,
                        {"approved": False, "reason": "Création du ticket refusée par l'opérateur."},
                        principal=principal,
                    )
                    st.session_state["messages"].append({"role": "assistant", **outcome})
                    st.rerun()
        render_bottom_spacer()

    # Handle queued sidebar prompt
    queued = st.session_state.pop("queued_prompt", None)
    if queued:
        submit_turn(service, principal, thread_id, active_doc_id, queued)
        st.rerun()

    # Chat input with optional image upload and native microphone voice recording
    chat_val = st.chat_input(
        "Posez votre question (texte, photo ou message vocal)…",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "wav", "ogg", "mp3", "m4a", "webm"],
        accept_audio=True,
    )
    if chat_val is not None:
        if isinstance(chat_val, str):
            prompt_text, photo_bytes, audio_bytes = chat_val.strip(), None, None
        else:
            prompt_text = (chat_val.text or "").strip()
            photo_bytes = None
            mic_audio = getattr(chat_val, "audio", None)
            audio_bytes = mic_audio.getvalue() if mic_audio is not None else None
            for f in getattr(chat_val, "files", None) or []:
                fname = (getattr(f, "name", "") or "").lower()
                ftype = (getattr(f, "type", "") or "").lower()
                if ftype.startswith("image/") or fname.endswith((".png", ".jpg", ".jpeg")):
                    if photo_bytes is None:
                        photo_bytes = f.getvalue()
                elif ftype.startswith("audio/") or fname.endswith((".wav", ".ogg", ".mp3", ".m4a", ".webm")):
                    if audio_bytes is None:
                        audio_bytes = f.getvalue()
        if prompt_text or photo_bytes or audio_bytes:
            submit_turn(
                service,
                principal,
                thread_id,
                active_doc_id,
                prompt_text,
                photo=photo_bytes,
                audio=audio_bytes,
            )
            st.rerun()


if __name__ == "__main__":
    main()
