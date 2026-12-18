"""Hierarchical multi-agent LangGraph orchestration for MaintiDoc."""

from __future__ import annotations

from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from ..knowledge import DocumentIndex, KnowledgeBase
from ..llm import OllamaLLM
from .doc_agent import build_doc_rag_agent
from .ops_agent import build_ops_itsm_agent
from .state import AgentState
from .supervisor import build_supervisor_nodes


def build_multi_agent_graph(
    *,
    kb: KnowledgeBase,
    get_index: Callable[[str], DocumentIndex],
    llm: OllamaLLM,
    mcp_server: Any,
    call_tool_fn: Callable[[Any, str, dict[str, Any]], dict[str, Any]],
    default_equipment_id: str = "SAN-LAB-2000",
    checkpointer: Any | None = None,
    doc_llm: OllamaLLM | None = None,
    ops_llm: OllamaLLM | None = None,
):
    """Compile the hierarchical Supervisor + DocRAGAgent + OpsITSMAgent LangGraph runtime."""
    sup = build_supervisor_nodes(llm=llm, default_equipment_id=default_equipment_id)
    doc_subgraph = build_doc_rag_agent(kb=kb, get_index=get_index, llm=doc_llm or llm)
    ops_subgraph = build_ops_itsm_agent(
        kb=kb,
        get_index=get_index,
        llm=ops_llm or llm,
        mcp_server=mcp_server,
        default_equipment_id=default_equipment_id,
        call_tool_fn=call_tool_fn,
    )

    def route_after_doc(state: AgentState) -> str:
        plan = state.get("agent_plan") or []
        if "ops_itsm_agent" in plan and state.get("handoff_only"):
            return "ops_itsm_agent"
        return END

    builder = StateGraph(AgentState)
    builder.add_node("supervisor", sup["supervisor_triage"])
    builder.add_node("smalltalk", sup["smalltalk_reply"])
    builder.add_node("access_denied", sup["access_denied"])
    builder.add_node("doc_rag_agent", doc_subgraph)
    builder.add_node("ops_itsm_agent", ops_subgraph)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        sup["route_from_supervisor"],
        {
            "smalltalk": "smalltalk",
            "access_denied": "access_denied",
            "doc_rag_agent": "doc_rag_agent",
            "ops_itsm_agent": "ops_itsm_agent",
        },
    )
    builder.add_edge("smalltalk", END)
    builder.add_edge("access_denied", END)
    builder.add_conditional_edges(
        "doc_rag_agent",
        route_after_doc,
        {"ops_itsm_agent": "ops_itsm_agent", END: END},
    )
    builder.add_edge("ops_itsm_agent", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


__all__ = [
    "AgentState",
    "build_doc_rag_agent",
    "build_multi_agent_graph",
    "build_ops_itsm_agent",
]
