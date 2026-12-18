"""SupervisorAgent: intent triage, follow-up rewriting, RBAC gate, and multi-agent routing."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ..llm import LLMError, OllamaLLM
from ..maintenance import suggest_maintenance_tool
from ..security import ROLE_PERMISSIONS
from ..text import fold, tokens
from .state import (
    ROUTER_SCHEMA,
    AgentState,
    _extract_equipment_id,
    _sanitize_equipment_id,
    append_history,
    append_trace,
    build_lc_messages,
    format_history,
)

_TECHNICAL_OVERRIDE_TERMS: tuple[str, ...] = (
    "shutdown",
    "remove",
    "disk-group",
    "failover",
    "powervault",
    "me5",
    "san-lab",
    "al-0",
    "diag-",
    "proc-",
    "disc-",
    "evenement",
    "voyant",
    "led",
    "disque",
    "controleur",
    "prix",
    "tarif",
    "kubernetes",
    "helm",
    "batterie",
    "ups",
    "raid",
    "lun",
    "zoning",
    "mpio",
)


_TICKET_DRAFT_PHRASES: tuple[str, ...] = (
    "prepare un ticket",
    "preparer un ticket",
    "cree un ticket",
    "creer un ticket",
    "ouvre un ticket",
    "ouvrir un ticket",
    "redige un ticket",
    "rediger un ticket",
    "brouillon de ticket",
    "create a ticket",
    "open a ticket",
    "prepare a ticket",
    "draft a ticket",
)


def _looks_technical(text: str) -> bool:
    folded = fold(text)
    return any(term in folded for term in _TECHNICAL_OVERRIDE_TERMS)


def _requests_ticket_draft(text: str) -> bool:
    folded = fold(text)
    return any(phrase in folded for phrase in _TICKET_DRAFT_PHRASES)


def build_supervisor_nodes(*, llm: OllamaLLM, default_equipment_id: str) -> dict[str, Any]:
    """Create SupervisorAgent nodes and routing predicate."""

    def supervisor_triage(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        _ = config
        user_message = (state.get("user_message") or "").strip()
        has_photo = bool(state.get("photo"))
        history = state.get("history") or []
        fallback_eq = _extract_equipment_id(
            user_message + "\n" + format_history(history, limit=4), default_equipment_id
        )

        if not user_message and has_photo:
            return {
                "active_agent": "supervisor",
                "intent": "documentation",
                "search_query": "voyant panneau supervision alarme schéma SAN",
                "next_query": "voyant panneau supervision alarme schéma SAN",
                "equipment_id": fallback_eq,
                "agent_plan": ["doc_rag_agent"],
                "handoff_only": False,
                "trace": append_trace(
                    state, "analyze", "Photo sans texte -> délégation vers doc_rag_agent", agent="supervisor"
                ),
            }

        system = (
            "Tu es le Superviseur (routeur d'intentions) de MaintiDoc, assistant documentaire de maintenance matérielle et SAN.\n"
            "Choisis exactement une intention :\n"
            "- documentation : toute question sur le manuel (matériel, boîtiers 2U/5U, Fibre Channel, iSCSI, SAS, "
            "zoning, MPIO, contrôleurs, disques, PCM/PSU/FCM/DDIC, codes d'alarme ou d'événement, voyants/LED, "
            "procédures, règles de sécurité/ESD, commandes CLI, ou interprétation d'une photo).\n"
            "- equipment_history : demande d'historique d'interventions, événements passés ou antécédents d'un équipement/composant.\n"
            "- open_tickets : demande de liste des tickets ouverts.\n"
            "- create_ticket : demande explicite de créer, préparer ou ouvrir un brouillon de ticket de maintenance "
            "(y compris si l'utilisateur demande aussi d'expliquer la cause ou la procédure : choisis create_ticket pour combiner manuel + ticket).\n"
            "- smalltalk : UNIQUEMENT salutation, remerciement ou conversation d'accueil sans demande technique ni photo.\n"
            "Réécris search_query en une requête autonome en français intégrant le contexte de l'historique "
            "(ex. si l'utilisateur répond juste 'AL-01' après une demande de code d'alarme pour un voyant orange, "
            "écris 'Alarme AL-01 voyant orange signification procédure').\n"
            f"Pour equipment_id, utilise l'identifiant mentionné ou '{fallback_eq}' par défaut."
        )
        user = (
            f"Historique récent :\n{format_history(history)}\n\n"
            f"Photo jointe : {'oui' if has_photo else 'non'}\n"
            f"Message utilisateur : {user_message}"
        )

        intent = "documentation"
        search_query = user_message
        equipment_id = fallback_eq
        used_fallback = False
        try:
            routed = llm.chat_json(system=system, user=user, schema=ROUTER_SCHEMA, num_predict=180)
            intent = routed.get("intent") or "documentation"
            search_query = (routed.get("search_query") or user_message).strip()
            equipment_id = _sanitize_equipment_id(routed.get("equipment_id"), fallback_eq)
        except LLMError:
            used_fallback = True
            tool_hint = suggest_maintenance_tool(user_message)
            intent = {
                "get_equipment_history": "equipment_history",
                "get_open_tickets": "open_tickets",
                "ticket_draft": "create_ticket",
            }.get(tool_hint, "documentation")
            if len(tokens(user_message, drop_stopwords=False)) <= 3 and history:
                last_user = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
                if last_user:
                    search_query = f"{last_user} {user_message}".strip()

        # Prevent false smalltalk classification on technical commands, equipment codes, or photos
        if intent == "smalltalk" and (has_photo or _looks_technical(user_message)):
            intent = "documentation"

        # Compound "explain + prepare a ticket" requests must run the 2-agent DocRAG -> OpsITSM pipeline
        if intent == "documentation" and _requests_ticket_draft(user_message):
            intent = "create_ticket"

        # Preserve self-contained first-turn technical questions verbatim to prevent router terminology drift
        if not history and len(user_message) >= 12 and intent == "documentation":
            search_query = user_message
        if not search_query:
            search_query = user_message or "manuel maintenance SAN"

        if intent == "smalltalk":
            agent_plan: list[str] = []
            handoff_only = False
        elif intent == "documentation":
            agent_plan = ["doc_rag_agent"]
            handoff_only = False
        elif intent == "open_tickets":
            agent_plan = ["ops_itsm_agent"]
            handoff_only = False
        else:
            # Collaborative 2-agent execution: DocRAGAgent retrieves manual context, OpsITSMAgent runs MCP/HITL
            agent_plan = ["doc_rag_agent", "ops_itsm_agent"]
            handoff_only = True

        note = f"intent={intent} · eq={equipment_id} · plan={agent_plan or ['smalltalk']} · query=« {search_query[:70]} »"
        if used_fallback:
            note += " (fallback lexical)"
        trace = append_trace(state, "analyze", note, agent="supervisor")

        perms = ROLE_PERMISSIONS.get(state.get("actor_role") or "viewer", frozenset())
        rbac_ok = not (
            (intent in {"equipment_history", "open_tickets"} and "mcp:read" not in perms)
            or (intent == "create_ticket" and "tickets:draft" not in perms)
        )
        if agent_plan and rbac_ok:
            plan_txt = " -> ".join(agent_plan)
            trace.append({
                "agent": "supervisor",
                "step": "handoff",
                "detail": f"Délégation multi-agents : {plan_txt}",
            })

        return {
            "active_agent": "supervisor",
            "intent": intent,
            "search_query": search_query,
            "next_query": search_query,
            "equipment_id": equipment_id,
            "agent_plan": agent_plan,
            "handoff_only": handoff_only,
            "lc_messages": build_lc_messages(system, user, intent),
            "trace": trace,
        }

    def smalltalk_reply(state: AgentState) -> dict[str, Any]:
        answer = (
            "Bonjour ! Je suis **MaintiDoc**, votre assistant documentaire de maintenance matérielle et SAN. "
            "Posez une question sur le manuel (architecture, boîtiers, ports, voyants/LED, codes d'alarme ou "
            "d'événement, procédures), joignez une photo de panneau, consultez l'historique ou les tickets ouverts, "
            "ou demandez un brouillon de ticket."
        )
        return {
            "active_agent": "supervisor",
            "status": "answered",
            "answer": answer,
            "citations": [],
            "uncertainties": [],
            "clarification_question": None,
            "evidence_pack": [],
            "trace": append_trace(state, "smalltalk", "Réponse d'accueil sans recherche.", agent="supervisor"),
            "history": append_history(state, state.get("user_message", ""), answer),
        }

    def access_denied(state: AgentState) -> dict[str, Any]:
        role = state.get("actor_role") or "viewer"
        intent = state.get("intent") or "action"
        answer = (
            f"Accès refusé : votre rôle actuel (`{role}`) ne dispose pas des droits requis pour cette opération "
            f"(`{intent}`). Connectez-vous avec un compte `technician`, `approver` ou `admin`."
        )
        return {
            "active_agent": "supervisor",
            "status": "error",
            "answer": answer,
            "citations": [],
            "uncertainties": [],
            "clarification_question": None,
            "evidence_pack": [],
            "trace": append_trace(state, "rbac_deny", f"role={role} refusé pour intent={intent}", agent="supervisor"),
            "history": append_history(state, state.get("user_message", ""), answer),
        }

    def route_from_supervisor(state: AgentState) -> str:
        intent = state.get("intent", "documentation")
        perms = ROLE_PERMISSIONS.get(state.get("actor_role") or "viewer", frozenset())
        if intent == "smalltalk":
            return "smalltalk"
        if intent in {"equipment_history", "open_tickets"} and "mcp:read" not in perms:
            return "access_denied"
        if intent == "create_ticket" and "tickets:draft" not in perms:
            return "access_denied"
        if intent == "open_tickets":
            return "ops_itsm_agent"
        return "doc_rag_agent"

    return {
        "supervisor_triage": supervisor_triage,
        "smalltalk_reply": smalltalk_reply,
        "access_denied": access_denied,
        "route_from_supervisor": route_from_supervisor,
    }
