"""Telegram bot frontend for MaintiDoc (Milestone 7).

Uses long-polling (no public HTTPS webhook required) and delegates every request
to the MaintiDoc FastAPI backend (`MAINTIDOC_API_URL`) so RBAC, document ACLs,
and server-side HITL ticket approval remain enforced in one place.

Run:
    TELEGRAM_BOT_TOKEN=<token> MAINTIDOC_API_URL=http://127.0.0.1:8000 \\
        python -m maintidoc.telegram_bot
"""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from typing import Any

from .api_client import MaintiDocAPIClient
from .config import load_dotenv_file
from .logging_utils import configure_logging
from .security import AuthenticationError, AuthorizationError, Principal

_TAG_RE = re.compile(r"\[([EH]\d+)\]")


def format_bot_reply(turn: dict[str, Any], *, max_chars: int = 3800) -> str:
    """Format a MaintiDoc API turn response cleanly for chat channels."""
    pack = turn.get("evidence_pack") or []
    by_tag = {item["tag"]: item.get("label") or item.get("id", item["tag"]) for item in pack}
    answer = _TAG_RE.sub(lambda m: f"[{by_tag.get(m.group(1), m.group(1))}]", str(turn.get("answer") or ""))

    lines: list[str] = []
    if turn.get("transcript"):
        lines.append(f"🎤 « {turn['transcript']} »\n")
    if answer:
        lines.append(answer)
    if turn.get("clarification_question"):
        lines.append(f"\nQuestion : {turn['clarification_question']}")
    pending = turn.get("pending_approval")
    if pending:
        draft = pending.get("draft") or {}
        lines.append(
            f"\nBrouillon de ticket :\n"
            f"- Équipement : {draft.get('equipment_id')}\n"
            f"- Titre : {draft.get('title')}\n"
            f"- Description : {str(draft.get('description') or '')[:400]}"
        )
    cits = turn.get("citations") or []
    if cits and pack:
        cited_labels = [by_tag.get(c, c) for c in cits if c in by_tag]
        if cited_labels:
            lines.append("\nSources : " + " · ".join(cited_labels[:5]))
    text = "\n".join(lines).strip() or "Aucune réponse générée."
    return text[:max_chars]


def parse_callback_action(data: str) -> tuple[str, str] | None:
    """Parse 'approve:<thread_id>' or 'reject:<thread_id>' inline button payloads."""
    if ":" not in data:
        return None
    action, thread_id = data.split(":", 1)
    if action in {"approve", "reject"} and thread_id.strip():
        return action, thread_id.strip()
    return None


class TelegramBotSessionStore:
    """Maps Telegram user IDs to authenticated MaintiDoc Principals and active thread IDs."""

    def __init__(
        self,
        api: MaintiDocAPIClient,
        *,
        default_username: str = "",
        default_password: str = "",
        allowed_user_ids: set[int] | None = None,
    ) -> None:
        self.api = api
        self.default_username = default_username
        self.default_password = default_password
        self.allowed_user_ids = allowed_user_ids or set()
        self._principals: dict[int, Principal] = {}
        self._threads: dict[int, str] = {}

    def is_allowed(self, telegram_user_id: int) -> bool:
        return not self.allowed_user_ids or telegram_user_id in self.allowed_user_ids

    def login_user(self, telegram_user_id: int, username: str, password: str) -> Principal:
        principal, _ = self.api.login(username, password)
        self._principals[telegram_user_id] = principal
        self._threads[telegram_user_id] = f"tg-{telegram_user_id}-{uuid.uuid4().hex[:8]}"
        return principal

    def ensure_principal(self, telegram_user_id: int) -> Principal:
        if telegram_user_id in self._principals:
            return self._principals[telegram_user_id]
        if self.default_username and self.default_password:
            return self.login_user(telegram_user_id, self.default_username, self.default_password)
        raise AuthenticationError("Non connecté. Utilisez /login <utilisateur> <mot_de_passe>.")

    def thread_for(self, telegram_user_id: int, *, reset: bool = False) -> str:
        if reset or telegram_user_id not in self._threads:
            self._threads[telegram_user_id] = f"tg-{telegram_user_id}-{uuid.uuid4().hex[:8]}"
        return self._threads[telegram_user_id]


def run_telegram_bot() -> None:
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
    from telegram.ext import ApplicationBuilder, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

    load_dotenv_file()
    logger = configure_logging(os.getenv("MAINTIDOC_LOG_FORMAT", "text"))
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not bot_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is required to start the Telegram bot.")

    api_url = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8000").strip()
    allowed_raw = os.getenv("TELEGRAM_ALLOWED_USERS", "").strip()
    allowed_ids = {int(x.strip()) for x in allowed_raw.split(",") if x.strip().isdigit()}
    api = MaintiDocAPIClient(api_url)
    sessions = TelegramBotSessionStore(
        api,
        default_username=os.getenv("TELEGRAM_BOT_USERNAME", "approver").strip(),
        default_password=os.getenv("TELEGRAM_BOT_PASSWORD", "approver123").strip(),
        allowed_user_ids=allowed_ids,
    )

    async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message:
            return
        if not sessions.is_allowed(update.effective_user.id):
            await update.message.reply_text("Accès non autorisé sur ce bot.")
            return
        await update.message.reply_text(
            "Bienvenue sur MaintiDoc (Telegram) !\n"
            "Posez une question technique ou envoyez une photo de panneau/LED.\n"
            "Commandes : /login <user> <pass>, /tickets [equipement], /new, /status"
        )

    async def cmd_login(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message:
            return
        if not sessions.is_allowed(update.effective_user.id):
            await update.message.reply_text("Accès non autorisé.")
            return
        if len(context.args or []) < 2:
            await update.message.reply_text("Usage : /login <utilisateur> <mot_de_passe>")
            return
        username, password = context.args[0], context.args[1]
        try:
            principal = await asyncio.to_thread(sessions.login_user, update.effective_user.id, username, password)
            await update.message.reply_text(
                f"Connecté en tant que {principal.username} (rôle : {principal.role}, groupes : {', '.join(principal.groups)})."
            )
        except Exception as exc:
            await update.message.reply_text(f"Échec de connexion : {exc}")

    async def cmd_new(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message:
            return
        tid = sessions.thread_for(update.effective_user.id, reset=True)
        await update.message.reply_text(f"Nouvelle conversation démarrée ({tid}).")

    async def cmd_tickets(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message:
            return
        if not sessions.is_allowed(update.effective_user.id):
            return
        eq = context.args[0] if context.args else ""
        try:
            principal = await asyncio.to_thread(sessions.ensure_principal, update.effective_user.id)
            res = await asyncio.to_thread(api.open_tickets, eq, principal=principal)
            items = res.get("items") or []
            if not items:
                await update.message.reply_text("Aucun ticket ouvert.")
                return
            lines = [f"- {t['ticket_id']} ({t['equipment_id']}) : {t['title']}" for t in items[:15]]
            await update.message.reply_text("\n".join(lines))
        except Exception as exc:
            await update.message.reply_text(f"Erreur : {exc}")

    async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message:
            return
        if not sessions.is_allowed(update.effective_user.id):
            return
        try:
            principal = await asyncio.to_thread(sessions.ensure_principal, update.effective_user.id)
            st = await asyncio.to_thread(api.status, principal=principal)
            doc = (st.get("document") or {}).get("name", "aucun")
            agents = st.get("agents") or {}
            agents_line = (
                f"\nAgents : Superviseur={agents.get('supervisor')} · "
                f"DocRAG={agents.get('doc_rag_agent')} · OpsITSM={agents.get('ops_itsm_agent')}"
                if agents
                else ""
            )
            await update.message.reply_text(
                f"Modèle : {st.get('model')} | Document : {doc}\n"
                f"Backend tickets : {st.get('ticketing_backend')} | Checkpointer : {st.get('checkpointer')}"
                f"{agents_line}"
            )
        except Exception as exc:
            await update.message.reply_text(f"Erreur : {exc}")

    async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message:
            return
        uid = update.effective_user.id
        if not sessions.is_allowed(uid):
            await update.message.reply_text("Accès non autorisé.")
            return
        text = (update.message.text or update.message.caption or "").strip()
        photo_bytes: bytes | None = None
        audio_bytes: bytes | None = None
        if update.message.photo:
            tg_file = await update.message.photo[-1].get_file()
            photo_bytes = bytes(await tg_file.download_as_bytearray())
        elif update.message.document and (update.message.document.mime_type or "").startswith("image/"):
            tg_file = await update.message.document.get_file()
            photo_bytes = bytes(await tg_file.download_as_bytearray())
        voice_obj = update.message.voice or update.message.audio
        if voice_obj is not None:
            tg_audio = await voice_obj.get_file()
            audio_bytes = bytes(await tg_audio.download_as_bytearray())
        elif update.message.document and (update.message.document.mime_type or "").startswith("audio/"):
            tg_audio = await update.message.document.get_file()
            audio_bytes = bytes(await tg_audio.download_as_bytearray())
        if not text and not photo_bytes and not audio_bytes:
            return

        try:
            await update.message.chat.send_action("typing")
        except Exception:
            pass

        try:
            principal = await asyncio.to_thread(sessions.ensure_principal, uid)
            thread_id = sessions.thread_for(uid)
            if audio_bytes:
                turn = await asyncio.to_thread(
                    api.ask_audio,
                    thread_id,
                    audio_bytes,
                    principal=principal,
                    message=text,
                    photo=photo_bytes,
                )
            else:
                turn = await asyncio.to_thread(
                    api.ask, thread_id, text, principal=principal, photo=photo_bytes
                )
            reply = format_bot_reply(turn)
            pending = turn.get("pending_approval")
            if pending:
                buttons = []
                if pending.get("can_approve"):
                    buttons.append(InlineKeyboardButton("Approuver et créer", callback_data=f"approve:{thread_id}"))
                buttons.append(InlineKeyboardButton("Refuser", callback_data=f"reject:{thread_id}"))
                await update.message.reply_text(reply, reply_markup=InlineKeyboardMarkup([buttons]))
            else:
                await update.message.reply_text(reply)
        except (AuthenticationError, AuthorizationError) as exc:
            await update.message.reply_text(f"Accès refusé : {exc}")
        except Exception as exc:
            logger.exception("Telegram message error")
            await update.message.reply_text(f"Erreur MaintiDoc : {exc}")

    async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not query or not update.effective_user:
            return
        await query.answer()
        parsed = parse_callback_action(query.data or "")
        if not parsed:
            return
        action, thread_id = parsed
        try:
            principal = await asyncio.to_thread(sessions.ensure_principal, update.effective_user.id)
            decision = (
                {"approved": True}
                if action == "approve"
                else {"approved": False, "reason": "Création du ticket refusée via Telegram."}
            )
            outcome = await asyncio.to_thread(api.resume, thread_id, decision, principal=principal)
            await query.edit_message_text(format_bot_reply(outcome))
        except Exception as exc:
            await query.edit_message_text(f"Action impossible : {exc}")

    logger.info("Starting MaintiDoc Telegram bot against %s", api_url)
    app = ApplicationBuilder().token(bot_token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(CommandHandler("login", cmd_login))
    app.add_handler(CommandHandler("new", cmd_new))
    app.add_handler(CommandHandler("tickets", cmd_tickets))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(
        MessageHandler(
            (filters.TEXT | filters.PHOTO | filters.VOICE | filters.AUDIO | filters.Document.IMAGE | filters.Document.AUDIO)
            & ~filters.COMMAND,
            handle_message,
        )
    )
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    run_telegram_bot()
