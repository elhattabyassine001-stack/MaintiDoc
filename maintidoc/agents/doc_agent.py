"""DocRAGAgent: compiled LangGraph subgraph for hybrid multimodal retrieval and grounded doc synthesis."""

from __future__ import annotations

from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from ..knowledge import DocumentIndex, Hit, KnowledgeBase
from ..llm import OllamaLLM
from ..text import tokens
from .state import (
    MAX_RETRIEVAL_RETRIES,
    AgentState,
    _build_evidence_pack,
    append_trace,
    synthesize_grounded_answer,
)

AGENT_ID = "doc_rag_agent"

PHOTO_QUERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "search_query": {"type": "string"},
    },
    "required": ["search_query"],
}


def _extract_photo_query(llm: OllamaLLM, photo: bytes, raw_msg: str) -> str:
    """Use the VLM to turn a user photo into French technical search keywords when initial retrieval is weak."""
    system = (
        "Tu es un extracteur de mots-clés techniques pour une recherche documentaire SAN / Dell PowerVault ME5.\n"
        "Observe attentivement la photo (logo, numéro de modèle exact ex. ME5084/ME5024/ME5012, boîtier 2U ou 5U, "
        "face avant/tiroirs ou panneau arrière/contrôleur/ports, panneau OPS, affichage 2 chiffres, couleur des voyants LED).\n"
        "Retourne dans search_query une courte requête de recherche en français (8 à 16 mots techniques précis, sans ponctuation inutile)."
    )
    user = f"Question utilisateur : {raw_msg or 'Identifier le matériel et les voyants visibles.'}"
    try:
        res = llm.chat_json(
            system=system,
            user=user,
            schema=PHOTO_QUERY_SCHEMA,
            images=[photo],
            num_predict=90,
        )
        return str(res.get("search_query") or "").strip()
    except Exception:
        return ""


def build_doc_rag_agent(
    *,
    kb: KnowledgeBase,
    get_index: Callable[[str], DocumentIndex],
    llm: OllamaLLM,
):
    """Build and compile the DocRAGAgent subgraph (no child checkpointer)."""

    def retrieve(state: AgentState) -> dict[str, Any]:
        index = get_index(state["document_id"])
        retries = int(state.get("retries", 0))
        query = (state.get("next_query") or state.get("search_query") or state.get("user_message") or "").strip()
        photo = state.get("photo")
        allowed_groups = state.get("actor_groups")
        new_hits = kb.search(index, query, photo=photo, allowed_groups=allowed_groups, limit=6)
        new_dicts = [hit.to_dict() for hit in new_hits]

        if retries > 0 and state.get("hits"):
            merged_by_id: dict[str, dict[str, Any]] = {h["id"]: h for h in state["hits"]}
            for item in new_dicts:
                existing = merged_by_id.get(item["id"])
                if existing is None or item["score"] > existing["score"]:
                    merged_by_id[item["id"]] = item
            combined = sorted(merged_by_id.values(), key=lambda h: -h["score"])[:8]
        else:
            combined = new_dicts

        ids_preview = ", ".join(h["id"] for h in combined[:5]) or "aucun"
        return {
            "active_agent": AGENT_ID,
            "hits": combined,
            "retries": retries + 1 if state.get("should_retry") else retries,
            "should_retry": False,
            "trace": append_trace(
                state,
                "retrieve" if retries == 0 and not state.get("should_retry") else "retrieve_retry",
                f"query=« {query[:70]} » -> {len(combined)} preuves ({ids_preview})",
                agent=AGENT_ID,
            ),
        }

    def assess(state: AgentState) -> dict[str, Any]:
        index = get_index(state["document_id"])
        hits_dicts = state.get("hits") or []
        active_query = (state.get("next_query") or state.get("search_query") or "").strip()
        hit_objs = [
            Hit(
                evidence=index.records[h["id"]],
                score=float(h["score"]),
                signals=h.get("signals", {}),
                dense_score=float(h.get("dense_score", 0.0)),
            )
            for h in hits_dicts
            if h["id"] in index.records
        ]
        assessment = kb.assess(hit_objs, active_query)
        retries = int(state.get("retries", 0))
        should_retry = False
        next_query = active_query

        photo = state.get("photo")
        low_photo_cov = bool(photo) and retries == 0 and float(assessment.get("coverage", 0.0)) < 0.15
        if (not assessment["sufficient"] or low_photo_cov) and retries < MAX_RETRIEVAL_RETRIES:
            raw_msg = (state.get("user_message") or "").strip()
            candidate = ""
            if photo and retries == 0:
                candidate = _extract_photo_query(llm, photo, raw_msg)
            if not candidate and not assessment["sufficient"]:
                if raw_msg and raw_msg.casefold() != active_query.casefold():
                    candidate = raw_msg
                else:
                    candidate = " ".join(tokens(active_query))
            if candidate and candidate.casefold() != active_query.casefold():
                should_retry = True
                next_query = candidate

        detail = (
            f"sufficient={assessment['sufficient']} · dense={assessment.get('best_dense', 0)} "
            f"· cov={assessment.get('coverage', 0)} ({assessment['reason']})"
        )
        if should_retry:
            detail += f" -> retry avec « {next_query[:60]} »"
        return {
            "active_agent": AGENT_ID,
            "assessment": assessment,
            "should_retry": should_retry,
            "next_query": next_query,
            "trace": append_trace(state, "assess", detail, agent=AGENT_ID),
        }

    def handoff_to_ops(state: AgentState) -> dict[str, Any]:
        hits = state.get("hits") or []
        pack = _build_evidence_pack(hits, [])
        return {
            "active_agent": AGENT_ID,
            "evidence_pack": pack,
            "trace": append_trace(
                state,
                "handoff",
                f"Transfert de {len(hits)} preuves documentaires vers ops_itsm_agent",
                agent=AGENT_ID,
            ),
        }

    def generate(state: AgentState) -> dict[str, Any]:
        return synthesize_grounded_answer(
            state=state, kb=kb, get_index=get_index, llm=llm, agent_name=AGENT_ID
        )

    def route_after_assess(state: AgentState) -> str:
        if state.get("should_retry"):
            return "retrieve"
        if state.get("handoff_only"):
            return "handoff_to_ops"
        return "generate"

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("assess", assess)
    builder.add_node("handoff_to_ops", handoff_to_ops)
    builder.add_node("generate", generate)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "assess")
    builder.add_conditional_edges(
        "assess",
        route_after_assess,
        {"retrieve": "retrieve", "handoff_to_ops": "handoff_to_ops", "generate": "generate"},
    )
    builder.add_edge("handoff_to_ops", END)
    builder.add_edge("generate", END)
    return builder.compile()
