/**
 * MaintiDoc WhatsApp Web Bridge (Option 2: local, zero-cost, no Twilio).
 *
 * Uses @whiskeysockets/baileys (pure WebSocket — no Chromium required) to connect
 * directly to WhatsApp via Linked Devices QR code and delegates every message,
 * image, and HITL ticket decision to the MaintiDoc FastAPI backend
 * (MAINTIDOC_API_URL, default http://127.0.0.1:8000).
 */

import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";

import makeWASocket, {
  DisconnectReason,
  downloadMediaMessage,
  fetchLatestBaileysVersion,
  jidNormalizedUser,
  useMultiFileAuthState,
} from "@whiskeysockets/baileys";
import pino from "pino";
import qrcode from "qrcode-terminal";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "..");
const AUTH_DIR = path.join(__dirname, "auth_info");

// ---------------------------------------------------------------------------
// Load project ../.env without extra dependencies (never overwrites real env)
// ---------------------------------------------------------------------------
function loadDotenv(envPath) {
  if (!fs.existsSync(envPath)) return;
  const raw = fs.readFileSync(envPath, "utf8");
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#") || !trimmed.includes("=")) continue;
    const eqIdx = trimmed.indexOf("=");
    const key = trimmed.slice(0, eqIdx).trim();
    let val = trimmed.slice(eqIdx + 1).trim();
    if (
      (val.startsWith('"') && val.endsWith('"')) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    if (key && !(key in process.env)) {
      process.env[key] = val;
    }
  }
}

loadDotenv(path.join(PROJECT_ROOT, ".env"));

const API_URL = (process.env.MAINTIDOC_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
const DEFAULT_USER = (process.env.WHATSAPP_BOT_USERNAME || "approver").trim();
const DEFAULT_PASS = (process.env.WHATSAPP_BOT_PASSWORD || "approver123").trim();
const EXTERNAL_DEFAULT_USER = (process.env.WHATSAPP_EXTERNAL_USERNAME || "viewer").trim();
const EXTERNAL_DEFAULT_PASS = (process.env.WHATSAPP_EXTERNAL_PASSWORD || "viewer123").trim();
const ALLOWED_NUMBERS = new Set(
  (process.env.WHATSAPP_ALLOWED_NUMBERS || "")
    .split(",")
    .map((s) => s.replace(/[^\d]/g, "").trim())
    .filter(Boolean)
);
// Allow testing solo in WhatsApp "Message Yourself" chat (default: true)
const ALLOW_SELF_CHAT = (process.env.WHATSAPP_ALLOW_SELF_CHAT || "true").toLowerCase() !== "false";

const logger = pino({ level: process.env.WA_LOG_LEVEL || "warn" });

// Prevent transient Baileys offline-sync decryption/retry errors from crashing the bridge
process.on("unhandledRejection", (err) => {
  console.warn("[MaintiDoc WhatsApp] Ignored transient async error:", err?.message || err);
});
process.on("uncaughtException", (err) => {
  console.warn("[MaintiDoc WhatsApp] Caught runtime error:", err?.message || err);
});

// ---------------------------------------------------------------------------
// Per-JID session state (JWT token, LangGraph thread_id, pending HITL)
// ---------------------------------------------------------------------------
const sessions = new Map(); // jid -> { token, username, role, threadId, pendingThreadId }
const sentMessageIds = new Set(); // prevents self-reply loops in Message Yourself

function newThreadId(jid) {
  const shortJid = jid.split("@")[0].replace(/[^\w-]/g, "").slice(-10) || "wa";
  return `wa-${shortJid}-${crypto.randomBytes(4).toString("hex")}`;
}

async function apiLogin(username, password) {
  const res = await fetch(`${API_URL}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  const data = await res.json();
  return {
    token: data.access_token,
    username: data.principal?.username || username,
    role: data.principal?.role || "viewer",
    groups: data.principal?.groups || [],
  };
}

async function ensureSession(jid, isSelf = false) {
  const existing = sessions.get(jid);
  if (existing?.token) return existing;
  const user = isSelf ? DEFAULT_USER : EXTERNAL_DEFAULT_USER;
  const pass = isSelf ? DEFAULT_PASS : EXTERNAL_DEFAULT_PASS;
  const auth = await apiLogin(user, pass);
  const sess = {
    ...auth,
    threadId: newThreadId(jid),
    pendingThreadId: null,
  };
  sessions.set(jid, sess);
  return sess;
}

async function apiJson(pathname, token, { method = "GET", body = null } = {}) {
  const headers = { Authorization: `Bearer ${token}` };
  if (body !== null) headers["Content-Type"] = "application/json";
  const res = await fetch(`${API_URL}${pathname}`, {
    method,
    headers,
    body: body !== null ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  return res.json();
}

async function apiAsk(sess, message, photoBuffer = null) {
  if (photoBuffer) {
    const form = new FormData();
    form.append("thread_id", sess.threadId);
    form.append("message", message || "");
    form.append("photo", new Blob([photoBuffer], { type: "image/jpeg" }), "whatsapp_photo.jpg");
    const res = await fetch(`${API_URL}/chat/multimodal`, {
      method: "POST",
      headers: { Authorization: `Bearer ${sess.token}` },
      body: form,
    });
    if (!res.ok) {
      const errText = await res.text().catch(() => res.statusText);
      throw new Error(`HTTP ${res.status}: ${errText}`);
    }
    return res.json();
  }
  return apiJson("/chat", sess.token, {
    method: "POST",
    body: { thread_id: sess.threadId, message },
  });
}

async function apiAskAudio(sess, audioBuffer, mimeType = "audio/ogg", message = "") {
  const form = new FormData();
  form.append("thread_id", sess.pendingThreadId || sess.threadId);
  form.append("message", message || "");
  const cleanMime = (mimeType || "audio/ogg").split(";")[0].trim() || "audio/ogg";
  const ext = cleanMime.includes("mp4") || cleanMime.includes("m4a")
    ? "m4a"
    : cleanMime.includes("mpeg") || cleanMime.includes("mp3")
      ? "mp3"
      : cleanMime.includes("wav")
        ? "wav"
        : "ogg";
  form.append("audio", new Blob([audioBuffer], { type: cleanMime }), `whatsapp_voice.${ext}`);
  const res = await fetch(`${API_URL}/chat/audio`, {
    method: "POST",
    headers: { Authorization: `Bearer ${sess.token}` },
    body: form,
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  return res.json();
}

// ---------------------------------------------------------------------------
// Response formatter (matches Telegram/Discord citation + HITL formatting)
// ---------------------------------------------------------------------------
function formatReply(turn) {
  const pack = turn.evidence_pack || [];
  const byTag = Object.fromEntries(
    pack.map((item) => [item.tag, item.label || item.id || item.tag])
  );
  const answer = String(turn.answer || "").replace(
    /\[([EH]\d+)\]/g,
    (_, tag) => `[${byTag[tag] || tag}]`
  );

  const lines = [];
  if (turn.transcript) lines.push(`🎤 _« ${turn.transcript} »_\n`);
  if (answer) lines.push(answer);
  if (turn.clarification_question) {
    lines.push(`\nQuestion : ${turn.clarification_question}`);
  }
  if (turn.pending_approval) {
    const draft = turn.pending_approval.draft || {};
    lines.push(
      `\n*Brouillon de ticket (validation humaine requise) :*\n` +
        `- Équipement : ${draft.equipment_id || "?"}\n` +
        `- Titre : ${draft.title || "?"}\n` +
        `- Description : ${String(draft.description || "").slice(0, 400)}\n\n` +
        `Répondez *APPROUVER* pour créer le ticket ou *REFUSER* pour annuler.`
    );
  }
  const cits = turn.citations || [];
  if (cits.length && pack.length) {
    const labels = [...new Set(cits.filter((c) => byTag[c]).map((c) => byTag[c]))];
    if (labels.length) {
      lines.push(`\nSources : ${labels.slice(0, 5).join(" · ")}`);
    }
  }
  return (lines.join("\n").trim() || "Aucune réponse générée.").slice(0, 3800);
}

// ---------------------------------------------------------------------------
// Message extraction helpers
// ---------------------------------------------------------------------------
function extractTextAndImage(msg) {
  const m = msg.message || {};
  const inner = m.ephemeralMessage?.message || m.viewOnceMessage?.message || m;
  const text = (
    inner.conversation ||
    inner.extendedTextMessage?.text ||
    inner.imageMessage?.caption ||
    ""
  ).trim();
  const hasImage = Boolean(inner.imageMessage);
  const audioMsg = inner.audioMessage || null;
  const hasAudio = Boolean(audioMsg);
  const audioMime = audioMsg?.mimetype || "audio/ogg";
  return { text, hasImage, hasAudio, audioMime };
}

function isAllowedJid(jid, isSelf) {
  if (isSelf) return ALLOW_SELF_CHAT;
  if (ALLOWED_NUMBERS.size === 0) return true;
  const digits = jid.split("@")[0].replace(/[^\d]/g, "");
  return ALLOWED_NUMBERS.has(digits);
}

// ---------------------------------------------------------------------------
// Main Baileys connection loop
// ---------------------------------------------------------------------------
async function startWhatsAppBridge() {
  fs.mkdirSync(AUTH_DIR, { recursive: true });
  const { state, saveCreds } = await useMultiFileAuthState(AUTH_DIR);
  const { version } = await fetchLatestBaileysVersion();

  console.log(`[MaintiDoc WhatsApp] Starting bridge (Baileys WA v${version.join(".")}) -> ${API_URL}`);

  const sock = makeWASocket({
    version,
    auth: state,
    logger,
    browser: ["MaintiDoc", "Desktop", "1.0.0"],
    markOnlineOnConnect: false,
    syncFullHistory: false,
  });

  sock.ev.on("creds.update", saveCreds);

  async function sendReply(jid, text, quoted) {
    const sent = await sock.sendMessage(jid, { text }, quoted ? { quoted } : undefined);
    if (sent?.key?.id) {
      sentMessageIds.add(sent.key.id);
      if (sentMessageIds.size > 500) {
        const first = sentMessageIds.values().next().value;
        sentMessageIds.delete(first);
      }
    }
  }

  sock.ev.on("connection.update", (update) => {
    const { connection, lastDisconnect, qr } = update;
    if (qr) {
      console.log("\n=== SCAN THIS QR CODE IN WHATSAPP (Linked Devices -> Link a Device) ===\n");
      qrcode.generate(qr, { small: true });
      console.log("\n======================================================================\n");
    }
    if (connection === "open") {
      const me = sock.user?.id ? jidNormalizedUser(sock.user.id) : "unknown";
      const myLid = sock.user?.lid ? jidNormalizedUser(sock.user.lid) : "";
      console.log(`[MaintiDoc WhatsApp] Connected as ${me}${myLid ? ` (lid: ${myLid})` : ""}`);
      console.log(
        `[MaintiDoc WhatsApp] Ready! Send a message/photo from another chat or in 'Message Yourself' (self-chat=${ALLOW_SELF_CHAT}).`
      );
    } else if (connection === "close") {
      const statusCode = lastDisconnect?.error?.output?.statusCode;
      const loggedOut = statusCode === DisconnectReason.loggedOut;
      console.warn(`[MaintiDoc WhatsApp] Connection closed (code=${statusCode}, loggedOut=${loggedOut})`);
      if (!loggedOut) {
        setTimeout(() => startWhatsAppBridge(), 3000);
      } else {
        console.error("[MaintiDoc WhatsApp] Logged out. Delete whatsapp_bridge/auth_info and restart to scan a new QR.");
      }
    }
  });

  sock.ev.on("messages.upsert", async ({ messages, type }) => {
    if (type !== "notify") return;
    const myJid = sock.user?.id ? jidNormalizedUser(sock.user.id) : "";
    const myLid = sock.user?.lid ? jidNormalizedUser(sock.user.lid) : "";

    for (const msg of messages) {
      try {
        if (!msg.message || !msg.key?.remoteJid) continue;
        const jid = msg.key.remoteJid;
        if (jid === "status@broadcast") continue;
        if (msg.key.id && sentMessageIds.has(msg.key.id)) continue;

        const normJid = jidNormalizedUser(jid);
        const isGroup = jid.endsWith("@g.us");
        const isSelf =
          Boolean(msg.key.fromMe) &&
          ((Boolean(myJid) && normJid === myJid) || (Boolean(myLid) && normJid === myLid));

        // Ignore our own outbound messages to OTHER people (only allow self-chat when fromMe=true)
        if (msg.key.fromMe && !isSelf) continue;
        if (!isAllowedJid(jid, isSelf)) continue;

        const { text: rawText, hasImage, hasAudio, audioMime } = extractTextAndImage(msg);
        if (!rawText && !hasImage && !hasAudio) continue;
        console.log(
          `[MaintiDoc WhatsApp] Incoming (${isSelf ? "self" : isGroup ? "group" : "dm"} ${normJid}): ${
            hasImage ? "[photo] " : ""
          }${hasAudio ? "[voice] " : ""}${rawText.slice(0, 80)}`
        );

        let text = rawText;
        const lower = text.toLowerCase();

        // In group chats, require an explicit prefix or HITL keyword so the bot doesn't spam
        if (isGroup) {
          if (hasAudio && !rawText && process.env.WHATSAPP_VOICE_IN_GROUPS !== "true") continue;
          const isCmd =
            lower.startsWith("!maintidoc") ||
            lower.startsWith("!status") ||
            lower.startsWith("!tickets") ||
            lower.startsWith("!new") ||
            lower.startsWith("!login") ||
            lower.startsWith("!help") ||
            lower === "approuver" ||
            lower === "refuser";
          if (!isCmd) continue;
          if (lower.startsWith("!maintidoc")) {
            text = text.slice("!maintidoc".length).trim();
          }
        }

        // Commands
        if (lower === "!help") {
          await sendReply(
            jid,
            "*MaintiDoc (WhatsApp)*\n" +
              "Posez une question technique, envoyez un message vocal ou une photo de panneau/LED.\n" +
              "Commandes : `!status`, `!tickets [equipement]`, `!new`, `!login <user> <pass>`\n" +
              "Validation ticket : répondez `APPROUVER` ou `REFUSER`.",
            msg
          );
          continue;
        }

        if (lower.startsWith("!login")) {
          const parts = text.split(/\s+/);
          if (parts.length < 3) {
            await sendReply(jid, "Usage : `!login <utilisateur> <mot_de_passe>`", msg);
            continue;
          }
          try {
            const auth = await apiLogin(parts[1], parts[2]);
            sessions.set(jid, {
              ...auth,
              threadId: newThreadId(jid),
              pendingThreadId: null,
            });
            await sendReply(
              jid,
              `Connecté en tant que *${auth.username}* (rôle : ${auth.role}).`,
              msg
            );
          } catch (err) {
            await sendReply(jid, `Échec de connexion : ${err.message}`, msg);
          }
          continue;
        }

        if (lower === "!new") {
          const sess = await ensureSession(jid, isSelf);
          sess.threadId = newThreadId(jid);
          sess.pendingThreadId = null;
          await sendReply(jid, `Nouvelle conversation démarrée (${sess.threadId}).`, msg);
          continue;
        }

        if (lower === "!status") {
          const sess = await ensureSession(jid, isSelf);
          const st = await apiJson("/status", sess.token);
          const doc = st.document?.name || "aucun";
          const agents = st.agents || {};
          const agentsLine = agents.supervisor
            ? `\nAgents : Superviseur=${agents.supervisor} · DocRAG=${agents.doc_rag_agent} · OpsITSM=${agents.ops_itsm_agent}`
            : "";
          await sendReply(
            jid,
            `Connecté : ${sess.username} (${sess.role}) | Modèle : ${st.model} | Document : ${doc}\n` +
              `Backend tickets : ${st.ticketing_backend} | Checkpointer : ${st.checkpointer}` +
              agentsLine,
            msg
          );
          continue;
        }

        if (lower.startsWith("!tickets")) {
          const eq = text.split(/\s+/).slice(1).join(" ").trim();
          const sess = await ensureSession(jid, isSelf);
          const q = eq ? `?equipment_id=${encodeURIComponent(eq)}` : "";
          try {
            const res = await apiJson(`/tickets/open${q}`, sess.token);
            const items = res.items || [];
            if (!items.length) {
              await sendReply(jid, "Aucun ticket ouvert.", msg);
            } else {
              const lines = items
                .slice(0, 15)
                .map((t) => `- ${t.ticket_id} (${t.equipment_id}) : ${t.title}`);
              await sendReply(jid, lines.join("\n"), msg);
            }
          } catch (err) {
            if (String(err.message || "").includes("HTTP 403")) {
              await sendReply(
                jid,
                `Accès refusé : votre rôle actuel (${sess.role}) ne peut pas consulter les tickets.\n` +
                  "Authentifiez-vous avec `!login <utilisateur> <mot_de_passe>`.",
                msg
              );
            } else {
              throw err;
            }
          }
          continue;
        }

        // Show "typing..." while querying FastAPI
        await sock.sendPresenceUpdate("composing", jid).catch(() => {});

        const sess = await ensureSession(jid, isSelf);

        // HITL approval / rejection reply
        if (
          sess.pendingThreadId &&
          !hasImage &&
          ["approuver", "approve", "oui", "yes", "valider", "refuser", "reject", "non", "no"].includes(lower)
        ) {
          const approved = ["approuver", "approve", "oui", "yes", "valider"].includes(lower);
          const decision = approved
            ? { approved: true }
            : { approved: false, reason: "Création du ticket refusée via WhatsApp." };
          const outcome = await apiJson(
            `/threads/${encodeURIComponent(sess.pendingThreadId)}/approval`,
            sess.token,
            {
              method: "POST",
              body: decision,
            }
          );
          sess.pendingThreadId = null;
          await sendReply(jid, formatReply(outcome), msg);
          continue;
        }

        // Voice note transcription + chat / HITL resolution
        if (hasAudio) {
          const audioBuffer = await downloadMediaMessage(
            msg,
            "buffer",
            {},
            { logger, reuploadRequest: sock.updateMediaMessage }
          );
          const turn = await apiAskAudio(sess, audioBuffer, audioMime, text);
          sess.pendingThreadId = turn.pending_approval ? sess.threadId : null;
          await sendReply(jid, formatReply(turn), msg);
          continue;
        }

        // Optional photo download
        let photoBuffer = null;
        if (hasImage) {
          photoBuffer = await downloadMediaMessage(
            msg,
            "buffer",
            {},
            { logger, reuploadRequest: sock.updateMediaMessage }
          );
        }

        const turn = await apiAsk(sess, text, photoBuffer);
        sess.pendingThreadId = turn.pending_approval ? sess.threadId : null;
        await sendReply(jid, formatReply(turn), msg);
      } catch (err) {
        console.error("[MaintiDoc WhatsApp] Handler error:", err);
        try {
          if (msg.key?.remoteJid) {
            const emsg = String(err.message || err);
            const replyErr = emsg.includes("HTTP 403")
              ? "Accès refusé (403) : privilèges insuffisants. Utilisez `!login <utilisateur> <mot_de_passe>`."
              : `Erreur MaintiDoc : ${emsg}`;
            await sendReply(msg.key.remoteJid, replyErr, msg);
          }
        } catch {
          // ignore secondary send failures
        }
      } finally {
        if (msg.key?.remoteJid) {
          await sock.sendPresenceUpdate("paused", msg.key.remoteJid).catch(() => {});
        }
      }
    }
  });
}

startWhatsAppBridge().catch((err) => {
  console.error("[MaintiDoc WhatsApp] Fatal startup error:", err);
  process.exit(1);
});
