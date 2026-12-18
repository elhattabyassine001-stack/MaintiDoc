"""Discord bot frontend for MaintiDoc (Milestone 7).

Uses the Discord WebSocket gateway (no public HTTPS webhook required) with interactive
discord.ui.View buttons for human-in-the-loop ticket approval. All requests are
delegated to the MaintiDoc FastAPI backend (`MAINTIDOC_API_URL`).

Run:
    DISCORD_BOT_TOKEN=<token> MAINTIDOC_API_URL=http://127.0.0.1:8000 \\
        python -m maintidoc.discord_bot
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any

from .api_client import MaintiDocAPIClient
from .config import load_dotenv_file
from .logging_utils import configure_logging
from .security import AuthenticationError, AuthorizationError, Principal
from .telegram_bot import format_bot_reply


class DiscordSessionStore:
    """Maps Discord user IDs to authenticated MaintiDoc Principals and active threads."""

    def __init__(
        self,
        api: MaintiDocAPIClient,
        *,
        default_username: str = "",
        default_password: str = "",
    ) -> None:
        self.api = api
        self.default_username = default_username
        self.default_password = default_password
        self._principals: dict[int, Principal] = {}
        self._threads: dict[int, str] = {}

    def login_user(self, discord_user_id: int, username: str, password: str) -> Principal:
        principal, _ = self.api.login(username, password)
        self._principals[discord_user_id] = principal
        self._threads[discord_user_id] = f"dc-{discord_user_id}-{uuid.uuid4().hex[:8]}"
        return principal

    def ensure_principal(self, discord_user_id: int) -> Principal:
        if discord_user_id in self._principals:
            return self._principals[discord_user_id]
        if self.default_username and self.default_password:
            return self.login_user(discord_user_id, self.default_username, self.default_password)
        raise AuthenticationError("Non connecté. Utilisez !login <utilisateur> <mot_de_passe>.")

    def thread_for(self, discord_user_id: int, *, reset: bool = False) -> str:
        if reset or discord_user_id not in self._threads:
            self._threads[discord_user_id] = f"dc-{discord_user_id}-{uuid.uuid4().hex[:8]}"
        return self._threads[discord_user_id]


def run_discord_bot() -> None:
    import discord

    load_dotenv_file()
    logger = configure_logging(os.getenv("MAINTIDOC_LOG_FORMAT", "text"))
    token = os.getenv("DISCORD_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("DISCORD_BOT_TOKEN is required to start the Discord bot.")

    api_url = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8000").strip()
    api = MaintiDocAPIClient(api_url)
    sessions = DiscordSessionStore(
        api,
        default_username=os.getenv("DISCORD_BOT_USERNAME", "approver").strip(),
        default_password=os.getenv("DISCORD_BOT_PASSWORD", "approver123").strip(),
    )

    class TicketApprovalView(discord.ui.View):
        def __init__(self, thread_id: str, owner_id: int, can_approve: bool) -> None:
            super().__init__(timeout=600)
            self.thread_id = thread_id
            self.owner_id = owner_id
            if not can_approve:
                self.approve_btn.disabled = True

        async def _resolve(self, interaction: discord.Interaction, approved: bool) -> None:
            if interaction.user.id != self.owner_id:
                await interaction.response.send_message(
                    "Seul l'opérateur à l'origine de ce brouillon peut le valider ou le refuser.",
                    ephemeral=True,
                )
                return
            await interaction.response.defer()
            try:
                principal = await asyncio.to_thread(sessions.ensure_principal, interaction.user.id)
                decision = (
                    {"approved": True}
                    if approved
                    else {"approved": False, "reason": "Création du ticket refusée via Discord."}
                )
                outcome = await asyncio.to_thread(api.resume, self.thread_id, decision, principal=principal)
                for item in self.children:
                    item.disabled = True  # type: ignore[attr-defined]
                await interaction.edit_original_response(content=format_bot_reply(outcome, max_chars=1900), view=self)
            except Exception as exc:
                await interaction.followup.send(f"Action impossible : {exc}", ephemeral=True)

        @discord.ui.button(label="Approuver et créer", style=discord.ButtonStyle.success)
        async def approve_btn(self, interaction: discord.Interaction, _button: discord.ui.Button) -> None:
            await self._resolve(interaction, approved=True)

        @discord.ui.button(label="Refuser", style=discord.ButtonStyle.danger)
        async def reject_btn(self, interaction: discord.Interaction, _button: discord.ui.Button) -> None:
            await self._resolve(interaction, approved=False)

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready() -> None:
        logger.info("MaintiDoc Discord bot ready as %s (API=%s)", client.user, api_url)

    @client.event
    async def on_message(message: discord.Message) -> None:
        if message.author.bot:
            return
        is_dm = isinstance(message.channel, discord.DMChannel)
        mentioned = client.user is not None and client.user in message.mentions
        content = message.content.strip()
        if client.user is not None:
            content = content.replace(f"<@{client.user.id}>", "").replace(f"<@!{client.user.id}>", "").strip()
        if not is_dm and not mentioned and not content.startswith(("!maintidoc", "!login", "!tickets", "!new", "!status")):
            return
        if content.startswith("!maintidoc"):
            content = content[len("!maintidoc"):].strip()

        uid = message.author.id
        if content.startswith("!login"):
            parts = content.split()
            if len(parts) < 3:
                await message.reply("Usage : `!login <utilisateur> <mot_de_passe>`")
                return
            try:
                principal = await asyncio.to_thread(sessions.login_user, uid, parts[1], parts[2])
                await message.reply(f"Connecté en tant que **{principal.username}** (`{principal.role}`).")
            except Exception as exc:
                await message.reply(f"Échec de connexion : {exc}")
            return

        if content == "!new":
            tid = sessions.thread_for(uid, reset=True)
            await message.reply(f"Nouvelle conversation démarrée (`{tid}`).")
            return

        if content.startswith("!tickets"):
            parts = content.split(maxsplit=1)
            eq = parts[1].strip() if len(parts) > 1 else ""
            try:
                principal = await asyncio.to_thread(sessions.ensure_principal, uid)
                res = await asyncio.to_thread(api.open_tickets, eq, principal=principal)
                items = res.get("items") or []
                if not items:
                    await message.reply("Aucun ticket ouvert.")
                    return
                lines = [f"- `{t['ticket_id']}` ({t['equipment_id']}) : {t['title']}" for t in items[:15]]
                await message.reply("\n".join(lines)[:1900])
            except Exception as exc:
                await message.reply(f"Erreur : {exc}")
            return

        if content == "!status":
            try:
                principal = await asyncio.to_thread(sessions.ensure_principal, uid)
                st = await asyncio.to_thread(api.status, principal=principal)
                doc = (st.get("document") or {}).get("name", "aucun")
                agents = st.get("agents") or {}
                agents_line = (
                    f"\nAgents : Superviseur=`{agents.get('supervisor')}` · "
                    f"DocRAG=`{agents.get('doc_rag_agent')}` · OpsITSM=`{agents.get('ops_itsm_agent')}`"
                    if agents
                    else ""
                )
                await message.reply(
                    f"Modèle : `{st.get('model')}` · Document : `{doc}` · "
                    f"Tickets : `{st.get('ticketing_backend')}` · Checkpointer : `{st.get('checkpointer')}`"
                    f"{agents_line}"
                )
            except Exception as exc:
                await message.reply(f"Erreur : {exc}")
            return

        photo_bytes: bytes | None = None
        audio_bytes: bytes | None = None
        for att in message.attachments:
            ctype = (att.content_type or "").lower()
            fname = att.filename.lower()
            if photo_bytes is None and (ctype.startswith("image/") or fname.endswith((".png", ".jpg", ".jpeg"))):
                photo_bytes = await att.read()
            elif audio_bytes is None and (ctype.startswith("audio/") or fname.endswith((".ogg", ".opus", ".wav", ".mp3", ".m4a", ".webm"))):
                audio_bytes = await att.read()
        if not content and not photo_bytes and not audio_bytes:
            return

        async with message.channel.typing():
            try:
                principal = await asyncio.to_thread(sessions.ensure_principal, uid)
                thread_id = sessions.thread_for(uid)
                if audio_bytes:
                    turn = await asyncio.to_thread(
                        api.ask_audio,
                        thread_id,
                        audio_bytes,
                        principal=principal,
                        message=content,
                        photo=photo_bytes,
                        filename="discord_voice.ogg",
                    )
                else:
                    turn: dict[str, Any] = await asyncio.to_thread(
                        api.ask, thread_id, content, principal=principal, photo=photo_bytes
                    )
                reply = format_bot_reply(turn, max_chars=1900)
                pending = turn.get("pending_approval")
                if pending:
                    view = TicketApprovalView(thread_id, uid, bool(pending.get("can_approve")))
                    await message.reply(reply, view=view)
                else:
                    await message.reply(reply)
            except (AuthenticationError, AuthorizationError) as exc:
                await message.reply(f"Accès refusé : {exc}")
            except Exception as exc:
                logger.exception("Discord message error")
                await message.reply(f"Erreur MaintiDoc : {exc}")

    client.run(token)


if __name__ == "__main__":
    run_discord_bot()
