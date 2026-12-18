"""LangGraph multi-agent orchestrator entrypoint for MaintiDoc.

Graph topology (Supervisor + 2 compiled specialist subgraphs):
    START -> supervisor
      ├─ smalltalk          -> smalltalk -> END
      ├─ access_denied      -> access_denied -> END
      ├─ open_tickets       -> ops_itsm_agent(mcp_tools -> synthesize_ops) -> END
      ├─ documentation      -> doc_rag_agent(retrieve -> assess -(+1 retry)-> generate) -> END
      ├─ equipment_history  -> doc_rag_agent(handoff_only) -> ops_itsm_agent(mcp_tools -> synthesize_ops) -> END
      └─ create_ticket      -> doc_rag_agent(handoff_only) -> ops_itsm_agent(mcp_tools -> draft_ticket -> approval) -> END

Human-in-the-loop boundary:
    The `approval` node inside `ops_itsm_agent` calls `langgraph.types.interrupt(...)`
    and NEVER mints an approval token. The UI (or caller acting on explicit human
    confirmation) calls `approve_draft(...)` and resumes the graph with
    `Command(resume={"approved": True, "approval_token": ..., "draft": ...})`.
"""

from __future__ import annotations

from typing import Any, Callable

from .agents import build_multi_agent_graph
from .agents.state import (
    ANSWER_SCHEMA,
    DRAFT_SCHEMA,
    GENERATION_SYSTEM_PROMPT,
    MAX_FIGURE_IMAGES,
    MAX_HISTORY_MESSAGES,
    MAX_RETRIEVAL_RETRIES,
    ROUTER_SCHEMA,
    AgentState,
    _build_evidence_pack,
    _expand_grouped_tags,
    _extract_equipment_id,
    _normalize_tag,
    _remap_record_id_citations,
    _sanitize_equipment_id,
    _sanitize_generation,
    _validate_generation,
)
from .knowledge import DocumentIndex, KnowledgeBase
from .llm import OllamaLLM
from .mcp_client import call_tool


def build_agent(
    *,
    kb: KnowledgeBase,
    get_index: Callable[[str], DocumentIndex],
    llm: OllamaLLM,
    mcp_server: Any,
    default_equipment_id: str = "SAN-LAB-2000",
    checkpointer: Any | None = None,
    doc_llm: OllamaLLM | None = None,
    ops_llm: OllamaLLM | None = None,
):
    """Compile and return the stateful MaintiDoc multi-agent LangGraph runtime."""
    # Dynamic wrapper keeps `monkeypatch.setattr("maintidoc.agent.call_tool", ...)` working in tests.
    return build_multi_agent_graph(
        kb=kb,
        get_index=get_index,
        llm=llm,
        mcp_server=mcp_server,
        call_tool_fn=lambda server, name, arguments: call_tool(server, name, arguments),
        default_equipment_id=default_equipment_id,
        checkpointer=checkpointer,
        doc_llm=doc_llm,
        ops_llm=ops_llm,
    )


__all__ = [
    "ANSWER_SCHEMA",
    "DRAFT_SCHEMA",
    "GENERATION_SYSTEM_PROMPT",
    "MAX_FIGURE_IMAGES",
    "MAX_HISTORY_MESSAGES",
    "MAX_RETRIEVAL_RETRIES",
    "ROUTER_SCHEMA",
    "AgentState",
    "_build_evidence_pack",
    "_expand_grouped_tags",
    "_extract_equipment_id",
    "_normalize_tag",
    "_remap_record_id_citations",
    "_sanitize_equipment_id",
    "_sanitize_generation",
    "_validate_generation",
    "build_agent",
    "call_tool",
]
