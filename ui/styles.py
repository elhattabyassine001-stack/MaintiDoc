"""Feuille de style CSS centralisée pour l'interface Streamlit MaintiDoc.

Tout le CSS personnalisé de l'application est regroupé ici afin d'éviter
tout style inline dispersé dans `app.py`.
"""

from __future__ import annotations

import streamlit as st

APP_CSS = """
<style>
/* --- Mise en page générale & typographie --- */
.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3.5rem;
    max-width: 1120px;
}

h1 {
    letter-spacing: -0.02em;
    font-weight: 700 !important;
    margin-bottom: 0.2rem !important;
}

/* --- Barre latérale : surface, espacements et séparateurs doux --- */
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
    padding-bottom: 1.5rem;
}

[data-testid="stSidebar"] hr {
    margin: 0.75rem 0 !important;
    border-color: rgba(148, 163, 184, 0.14) !important;
}

/* --- Bouton d'ouverture / repli de la sidebar (chevron › / ‹ toujours visible et agrandi) --- */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] {
    opacity: 1 !important;
    visibility: visible !important;
}

[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stExpandSidebarButton"] button,
[data-testid="collapsedControl"] button {
    min-width: 2.35rem !important;
    min-height: 2.35rem !important;
    width: 2.35rem !important;
    height: 2.35rem !important;
    border-radius: 0.55rem !important;
    background-color: rgba(30, 41, 59, 0.92) !important;
    border: 1px solid rgba(148, 163, 184, 0.32) !important;
    color: #F8FAFC !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25) !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, transform 0.12s ease !important;
}

[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stExpandSidebarButton"] button:hover,
[data-testid="collapsedControl"] button:hover {
    background-color: rgba(59, 130, 246, 0.24) !important;
    border-color: #60A5FA !important;
}

[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stExpandSidebarButton"] svg,
[data-testid="collapsedControl"] svg {
    width: 1.25rem !important;
    height: 1.25rem !important;
}

/* --- Boutons standards et primaires plus sobres --- */
.stButton > button {
    border-radius: 0.55rem;
    font-weight: 500;
    border: 1px solid rgba(148, 163, 184, 0.2);
    transition: border-color 0.15s ease, background-color 0.15s ease;
}

.stButton > button:hover {
    border-color: rgba(96, 165, 250, 0.55);
}

.stButton > button[kind="primary"] {
    background: linear-gradient(180deg, #3B82F6 0%, #2563EB 100%);
    border: 1px solid rgba(147, 197, 253, 0.35);
    color: #FFFFFF;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(180deg, #60A5FA 0%, #3B82F6 100%);
}

/* --- Expanders & conteneurs encadrés --- */
[data-testid="stExpander"] {
    border-radius: 0.65rem !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    background-color: rgba(19, 28, 46, 0.45);
}

[data-testid="stChatMessage"] {
    border-radius: 0.75rem;
    padding: 0.85rem 1rem;
    border: 1px solid rgba(148, 163, 184, 0.12);
    background-color: rgba(19, 28, 46, 0.55);
    margin-bottom: 0.65rem;
}

/* --- Tableaux Markdown dans les réponses --- */
[data-testid="stChatMessage"] table {
    width: 100%;
    border-collapse: collapse;
    margin: 0.6rem 0;
    font-size: 0.92rem;
}

[data-testid="stChatMessage"] th {
    background-color: rgba(59, 130, 246, 0.14);
    text-align: left;
    padding: 0.5rem 0.7rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.25);
}

[data-testid="stChatMessage"] td {
    padding: 0.45rem 0.7rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
}

/* --- Barre latérale : carte profil & conversations --- */
.maintidoc-user-card {
    background-color: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 0.6rem;
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.65rem;
    font-size: 0.85rem;
    line-height: 1.4;
}

.maintidoc-user-card .maintidoc-role-pill {
    display: inline-block;
    padding: 0.08rem 0.45rem;
    border-radius: 999px;
    background-color: rgba(59, 130, 246, 0.18);
    border: 1px solid rgba(96, 165, 250, 0.35);
    color: #93C5FD;
    font-size: 0.75rem;
    font-weight: 600;
    margin-left: 0.35rem;
}

.maintidoc-user-card .maintidoc-groups {
    color: #94A3B8;
    font-size: 0.78rem;
    margin-top: 0.18rem;
}

.maintidoc-thread-active {
    background-color: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.38);
    border-left: 3px solid #3B82F6;
    border-radius: 0.5rem;
    padding: 0.48rem 0.65rem;
    font-size: 0.86rem;
    font-weight: 600;
    color: #F1F5F9;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton > button {
    min-height: 2.25rem;
    padding-left: 0.55rem;
    padding-right: 0.55rem;
}

/* --- En-tête du chat & état vide (chips de suggestions) --- */
.maintidoc-subtitle {
    color: #94A3B8;
    font-size: 0.96rem;
    margin-top: -0.15rem;
    margin-bottom: 0.75rem;
}

.maintidoc-empty-hero {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.55) 0%, rgba(19, 28, 46, 0.72) 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 0.85rem;
    padding: 1.25rem 1.4rem;
    margin: 0.65rem 0 1.15rem 0;
}

.maintidoc-empty-hero h3 {
    margin: 0 0 0.35rem 0;
    font-size: 1.08rem;
    font-weight: 600;
    color: #F1F5F9;
}

.maintidoc-empty-hero p {
    margin: 0;
    color: #94A3B8;
    font-size: 0.9rem;
}

.maintidoc-doc-chip {
    display: inline-block;
    margin-top: 0.65rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    background-color: rgba(59, 130, 246, 0.15);
    border: 1px solid rgba(96, 165, 250, 0.32);
    color: #BFDBFE;
    font-size: 0.8rem;
    font-weight: 500;
}

.maintidoc-chips-label {
    color: #94A3B8;
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin: 0.25rem 0 0.55rem 0;
}

/* --- Cartes d'erreur claires & lisibles --- */
.maintidoc-error-card {
    background-color: rgba(239, 68, 68, 0.1);
    border: 1px solid rgba(248, 113, 113, 0.35);
    border-left: 3px solid #EF4444;
    border-radius: 0.6rem;
    padding: 0.75rem 0.95rem;
    margin: 0.45rem 0 0.65rem 0;
}

.maintidoc-error-card .maintidoc-error-title {
    font-weight: 600;
    color: #FCA5A5;
    font-size: 0.93rem;
    margin-bottom: 0.25rem;
}

.maintidoc-error-card .maintidoc-error-body {
    color: #E2E8F0;
    font-size: 0.88rem;
    margin-bottom: 0.3rem;
}

.maintidoc-error-card .maintidoc-error-hint {
    color: #94A3B8;
    font-size: 0.82rem;
}

/* --- Cartes de sources compactes (Chantier 4) --- */
.maintidoc-sources-label {
    color: #94A3B8;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0.85rem 0 0.45rem 0;
}

.maintidoc-source-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-bottom: 0.35rem;
}

.maintidoc-source-tag {
    display: inline-block;
    padding: 0.08rem 0.45rem;
    border-radius: 0.35rem;
    background-color: rgba(59, 130, 246, 0.16);
    border: 1px solid rgba(96, 165, 250, 0.35);
    color: #93C5FD;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}

.maintidoc-source-kind {
    color: #94A3B8;
    font-size: 0.74rem;
    font-weight: 500;
    margin-left: 0.3rem;
}

.maintidoc-source-page {
    display: inline-block;
    padding: 0.08rem 0.45rem;
    border-radius: 999px;
    background-color: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #CBD5E1;
    font-size: 0.72rem;
    font-weight: 600;
    white-space: nowrap;
}

.maintidoc-source-title {
    color: #F1F5F9;
    font-size: 0.84rem;
    font-weight: 600;
    line-height: 1.32;
    margin-bottom: 0.35rem;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.maintidoc-source-excerpt {
    color: #94A3B8;
    font-size: 0.8rem;
    line-height: 1.4;
    margin-bottom: 0.45rem;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

/* --- Espaceur de bas de page (évite le chevauchement avec st.chat_input) --- */
.maintidoc-bottom-spacer {
    height: 2.5rem;
}
</style>
"""


def inject_styles() -> None:
    """Injecte la feuille de style CSS unique de MaintiDoc."""
    st.markdown(APP_CSS, unsafe_allow_html=True)


def render_user_badge(username: str, role: str, groups: tuple[str, ...] | list[str]) -> None:
    """Affiche une carte compacte pour l'utilisateur connecté dans la barre latérale."""
    from html import escape

    safe_user = escape(username)
    safe_role = escape(role)
    safe_groups = escape(", ".join(groups))
    st.markdown(
        f'<div class="maintidoc-user-card">'
        f'<strong>{safe_user}</strong><span class="maintidoc-role-pill">{safe_role}</span>'
        f'<div class="maintidoc-groups">Groupes : {safe_groups}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_active_thread_pill(title: str) -> None:
    """Affiche la conversation active avec un style doux (sans bouton plein agressif)."""
    from html import escape

    safe_title = escape(title)
    st.markdown(
        f'<div class="maintidoc-thread-active" title="{safe_title}">● {safe_title}</div>',
        unsafe_allow_html=True,
    )


def render_chat_subtitle(text: str) -> None:
    """Affiche le sous-titre synthétique sous le titre principal."""
    from html import escape

    st.markdown(f'<p class="maintidoc-subtitle">{escape(text)}</p>', unsafe_allow_html=True)


def render_empty_hero(doc_name: str, access_groups: tuple[str, ...] | list[str]) -> None:
    """Affiche la carte d'accueil épurée lorsque la conversation est vide."""
    from html import escape

    safe_doc = escape(doc_name)
    safe_groups = escape(", ".join(access_groups))
    st.markdown(
        f'<div class="maintidoc-empty-hero">'
        f'<h3>Comment puis-je vous aider ?</h3>'
        f'<p>Posez une question technique, joignez une photo de panneau ou de voyant, '
        f'consultez l\'historique d\'un équipement ou préparez un brouillon de ticket.</p>'
        f'<span class="maintidoc-doc-chip">{safe_doc} · {safe_groups}</span>'
        f'</div>'
        f'<div class="maintidoc-chips-label">Suggestions</div>',
        unsafe_allow_html=True,
    )


def render_error_card(title: str, message: str, hint: str = "", technical_detail: str = "") -> None:
    """Affiche une carte d'erreur lisible en français avec piste de résolution et détails repliés."""
    import re
    from html import escape

    def _inline_code(raw: str) -> str:
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", escape(raw))

    hint_html = f'<div class="maintidoc-error-hint">{_inline_code(hint)}</div>' if hint else ""
    st.markdown(
        f'<div class="maintidoc-error-card">'
        f'<div class="maintidoc-error-title">{escape(title)}</div>'
        f'<div class="maintidoc-error-body">{_inline_code(message)}</div>'
        f'{hint_html}'
        f'</div>',
        unsafe_allow_html=True,
    )
    if technical_detail:
        with st.expander("Détails techniques", expanded=False):
            st.code(technical_detail, language=None)


def render_copy_icon_button(text: str) -> None:
    """Affiche une icône de copie en un clic (presse-papiers) en haut à droite de la réponse."""
    import json

    import streamlit.components.v1 as components

    js_text = json.dumps(text, ensure_ascii=False)
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
          <style>
            html, body {{
              margin: 0;
              padding: 0;
              width: 100%;
              height: 100%;
              overflow: hidden;
              background: transparent;
              display: flex;
              align-items: center;
              justify-content: flex-end;
            }}
          </style>
        </head>
        <body>
          <button id="copy-btn" title="Copier la réponse" aria-label="Copier la réponse"
            style="
              width:32px;height:32px;padding:0;margin:0;box-sizing:border-box;
              border-radius:7px;cursor:pointer;
              background:rgba(30,41,59,0.85);border:1px solid rgba(148,163,184,0.28);
              color:#CBD5E1;display:inline-flex;align-items:center;justify-content:center;
              transition:all 0.15s ease;
            "
            onmouseover="this.style.borderColor='#60A5FA';this.style.color='#F8FAFC';this.style.background='rgba(59,130,246,0.22)';"
            onmouseout="if(!this.dataset.ok){{this.style.borderColor='rgba(148,163,184,0.28)';this.style.color='#CBD5E1';this.style.background='rgba(30,41,59,0.85)';}}"
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
              <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
            </svg>
          </button>
          <script>
            const btn = document.getElementById('copy-btn');
            const txt = {js_text};
            const copySvg = btn.innerHTML;
            const okSvg = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#4ADE80" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>';
            btn.addEventListener('click', async () => {{
              try {{
                await navigator.clipboard.writeText(txt);
              }} catch (e) {{
                const ta = document.createElement('textarea');
                ta.value = txt;
                ta.style.position = 'fixed';
                ta.style.opacity = '0';
                document.body.appendChild(ta);
                ta.select();
                document.execCommand('copy');
                document.body.removeChild(ta);
              }}
              btn.dataset.ok = '1';
              btn.title = 'Copié !';
              btn.style.borderColor = 'rgba(74,222,128,0.6)';
              btn.style.background = 'rgba(34,197,94,0.16)';
              btn.innerHTML = okSvg;
              setTimeout(() => {{
                delete btn.dataset.ok;
                btn.title = 'Copier la réponse';
                btn.style.borderColor = 'rgba(148,163,184,0.28)';
                btn.style.background = 'rgba(30,41,59,0.85)';
                btn.innerHTML = copySvg;
              }}, 1600);
            }});
          </script>
        </body>
        </html>
        """,
        height=36,
        width=36,
    )


def render_sources_heading(count: int) -> None:
    """Affiche le titre discret de la grille de sources citées."""
    label = "Source citée" if count == 1 else f"Sources citées ({count})"
    st.markdown(f'<div class="maintidoc-sources-label">{label}</div>', unsafe_allow_html=True)


def render_source_card_body(
    *,
    tag: str,
    kind_label: str,
    page_badge: str,
    title: str,
    excerpt: str = "",
) -> None:
    """Affiche l'en-tête, le titre et l'extrait d'une carte de source compacte."""
    from html import escape

    excerpt_html = f'<div class="maintidoc-source-excerpt">{escape(excerpt)}</div>' if excerpt else ""
    st.markdown(
        f'<div class="maintidoc-source-head">'
        f'  <div><span class="maintidoc-source-tag">{escape(tag)}</span>'
        f'  <span class="maintidoc-source-kind">{escape(kind_label)}</span></div>'
        f'  <span class="maintidoc-source-page">{escape(page_badge)}</span>'
        f'</div>'
        f'<div class="maintidoc-source-title" title="{escape(title)}">{escape(title)}</div>'
        f'{excerpt_html}',
        unsafe_allow_html=True,
    )


def render_bottom_spacer() -> None:
    """Ajoute un espacement bas via la classe CSS centralisée."""
    st.markdown('<div class="maintidoc-bottom-spacer"></div>', unsafe_allow_html=True)
