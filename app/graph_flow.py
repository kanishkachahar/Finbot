"""Bounded 3-node LangGraph workflow (plan -> tools -> verify) with server-bound RBAC."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.analytics import (
    AnalyticsAccessError,
    AnalyticsNotFoundError,
    AnalyticsValidationError,
    parse_analytics_spec_deterministic,
    parse_analytics_spec_with_llm,
    validate_and_execute_spec,
)
from app.calc import try_calculate_query
from app.config import get_settings
from app.rbac import get_allowed_departments
from app.router import is_enterprise_domain_query, is_greeting_or_chitchat, route_query
from app.schemas import RetrievedChunk, SourceCitation
from app.security import filter_output_for_role, inspect_prompt_injection


class FinBotGraphState(TypedDict, total=False):
    """State passed cleanly across the bounded 3-node LangGraph execution."""

    username: str
    role: str
    allowed_departments: List[str]
    query: str
    session_id: str
    top_k: Optional[int]
    history: List[Dict[str, str]]

    # Plan outputs
    intent: Literal["blocked", "chitchat", "calculator", "analytics", "upload_rag", "rag"]
    search_query: str
    explicit_upload_ask: bool
    is_upload_explain: bool

    # Tool outputs
    raw_answer: str
    raw_citations: List[SourceCitation]
    retrieved_chunks: List[RetrievedChunk]
    status: str
    record_history: bool

    # Verify outputs
    answer: str
    sources: List[SourceCitation]
    was_redacted: bool


def _verified_context(config: RunnableConfig, state: FinBotGraphState) -> Tuple[str, List[str], Any]:
    """Read server-verified role & runtime handles from RunnableConfig (fail-closed)."""
    configurable = config.get("configurable") or {}
    verified_role = str(configurable.get("verified_role") or state.get("role") or "")
    allowed_depts = get_allowed_departments(verified_role)
    qclient = configurable.get("qdrant_client")
    return verified_role, allowed_depts, qclient


def plan_node(state: FinBotGraphState, config: RunnableConfig) -> FinBotGraphState:
    """Inspect verified role, check injection defense, and classify query intent."""
    import app.rag as rag_mod

    verified_role, allowed_depts, _ = _verified_context(config, state)
    query = state["query"]
    history = state.get("history") or []

    injection_check = inspect_prompt_injection(query)
    if injection_check.blocked:
        return {
            "role": verified_role,
            "allowed_departments": allowed_depts,
            "intent": "blocked",
            "raw_answer": rag_mod.REFUSAL_MESSAGE,
            "raw_citations": [],
            "retrieved_chunks": [],
            "status": "refused_injection",
            "record_history": False,
        }

    if is_greeting_or_chitchat(query):
        return {
            "role": verified_role,
            "allowed_departments": allowed_depts,
            "intent": "chitchat",
            "search_query": query,
            "explicit_upload_ask": False,
            "is_upload_explain": False,
        }

    if try_calculate_query(query) is not None:
        return {
            "role": verified_role,
            "allowed_departments": allowed_depts,
            "intent": "calculator",
            "search_query": query,
            "explicit_upload_ask": False,
            "is_upload_explain": False,
        }

    if route_query(query) == "analytics":
        return {
            "role": verified_role,
            "allowed_departments": allowed_depts,
            "intent": "analytics",
            "search_query": query,
            "explicit_upload_ask": False,
            "is_upload_explain": False,
        }

    explicit_upload_ask = bool(rag_mod._UPLOAD_EXPLAIN_RE.search(query))
    is_upload_explain = explicit_upload_ask or (
        not history and bool(rag_mod._BARE_EXPLAIN_RE.match(query.strip()))
    )
    search_query = rag_mod._build_contextual_query(query, history)
    return {
        "role": verified_role,
        "allowed_departments": allowed_depts,
        "intent": "upload_rag" if is_upload_explain else "rag",
        "search_query": search_query,
        "explicit_upload_ask": explicit_upload_ask,
        "is_upload_explain": is_upload_explain,
    }


def _should_run_tools(state: FinBotGraphState) -> Literal["tools", "verify"]:
    """Route injection-blocked queries directly to verify without calling any tool."""
    if state.get("intent") == "blocked":
        return "verify"
    return "tools"


def _run_rag_tool(
    *,
    username: str,
    role: str,
    allowed_depts: Sequence[str],
    query: str,
    search_query: str,
    history: List[Dict[str, str]],
    top_k: Optional[int],
    is_upload_explain: bool,
    explicit_upload_ask: bool,
    client: Any,
) -> FinBotGraphState:
    import app.rag as rag_mod

    settings = get_settings()
    provider = settings.llm_provider.strip().lower()
    allowed_set = set(allowed_depts)

    if is_upload_explain:
        uploaded_chunks = rag_mod._retrieve_uploaded_doc_chunks(
            query=query,
            role=role,
            client=client,
            max_chunks=max(top_k or settings.top_k, 8),
        )
        if uploaded_chunks:
            chunks = uploaded_chunks
        elif explicit_upload_ask:
            return {
                "raw_answer": rag_mod.REFUSAL_MESSAGE,
                "raw_citations": [],
                "retrieved_chunks": [],
                "status": "denied_empty",
                "record_history": False,
            }
        else:
            chunks = rag_mod.retrieve_chunks(search_query, role=role, top_k=top_k, client=client)
            chunks = [c for c in chunks if c.department in allowed_set and role in c.allowed_roles]
    else:
        chunks = rag_mod.retrieve_chunks(search_query, role=role, top_k=top_k, client=client)
        chunks = [c for c in chunks if c.department in allowed_set and role in c.allowed_roles]

    mode = settings.retrieval_mode.strip().lower()
    mode_min_score = rag_mod.get_min_similarity_score(mode)
    upload_min_score = min(mode_min_score, 0.22)
    has_upload_hit = any(c.is_upload and c.score >= upload_min_score for c in chunks)
    top_passes_gate = bool(chunks) and (max(c.score for c in chunks) >= mode_min_score or has_upload_hit)

    if not top_passes_gate:
        if provider != "extractive" and not is_enterprise_domain_query(query):
            if role != "c_level":
                cross_chunks = rag_mod.retrieve_chunks(search_query, role="c_level", top_k=1, client=client)
                cross_threshold = (
                    upload_min_score
                    if (cross_chunks and cross_chunks[0].is_upload)
                    else rag_mod.get_cross_role_probe_score(mode)
                )
                if (
                    cross_chunks
                    and cross_chunks[0].score >= cross_threshold
                    and cross_chunks[0].department not in allowed_set
                ):
                    return {
                        "raw_answer": rag_mod.REFUSAL_MESSAGE,
                        "raw_citations": [],
                        "retrieved_chunks": [],
                        "status": "denied_empty",
                        "record_history": False,
                    }
            conv_ans = rag_mod.generate_conversational_answer(
                query=query,
                history=history,
                username=username,
                role=role,
                allowed_departments=list(allowed_depts),
            )
            return {
                "raw_answer": conv_ans,
                "raw_citations": [],
                "retrieved_chunks": [],
                "status": "allowed_general_chat",
                "record_history": True,
            }

        return {
            "raw_answer": rag_mod.REFUSAL_MESSAGE,
            "raw_citations": [],
            "retrieved_chunks": [],
            "status": "denied_empty",
            "record_history": False,
        }

    answer = rag_mod.generate_grounded_answer(query=query, chunks=chunks, history=history)
    is_refusal = answer.strip().rstrip(".") == rag_mod.REFUSAL_MESSAGE.rstrip(".")
    citations: List[SourceCitation] = []
    seen_citations: set[Tuple[str, str, str]] = set()
    if not is_refusal:
        for ch in chunks:
            key = (ch.department, ch.source_file, ch.section)
            if key not in seen_citations:
                seen_citations.add(key)
                citations.append(
                    SourceCitation(
                        department=ch.department,
                        source_file=ch.source_file,
                        section=ch.section,
                        score=ch.score,
                    )
                )

    return {
        "raw_answer": answer,
        "raw_citations": citations,
        "retrieved_chunks": chunks,
        "status": "denied_empty" if is_refusal else "allowed",
        "record_history": True,
    }


def tools_node(state: FinBotGraphState, config: RunnableConfig) -> FinBotGraphState:
    """Execute the selected deterministic or RBAC-filtered retrieval tool."""
    import app.rag as rag_mod

    verified_role, allowed_depts, qclient = _verified_context(config, state)
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()

    username = state["username"]
    intent = state.get("intent", "rag")
    query = state["query"]
    history = state.get("history") or []
    top_k = state.get("top_k")

    if intent == "chitchat":
        conv_ans = rag_mod.generate_conversational_answer(
            query=query,
            history=history,
            username=username,
            role=verified_role,
            allowed_departments=list(allowed_depts),
        )
        return {
            "raw_answer": conv_ans,
            "raw_citations": [],
            "retrieved_chunks": [],
            "status": "allowed_general_chat",
            "record_history": True,
        }

    if intent == "calculator":
        calc_res = try_calculate_query(query)
        if calc_res is not None:
            ans, cite = calc_res
            return {
                "raw_answer": ans,
                "raw_citations": [cite],
                "retrieved_chunks": [],
                "status": "allowed_calculator",
                "record_history": True,
            }

    if intent == "analytics":
        if provider == "extractive":
            spec = parse_analytics_spec_deterministic(query, verified_role)
        else:
            def _json_caller(prompt_text: str) -> str:
                msgs = [
                    {"role": "system", "content": "Return ONLY a valid JSON object matching the requested schema."},
                    {"role": "user", "content": prompt_text},
                ]
                return rag_mod._call_active_llm(msgs) if provider in {"ollama", "groq", "openai"} else ""

            spec = parse_analytics_spec_with_llm(query, verified_role, _json_caller)

        if spec is not None:
            try:
                ans_text, citation = validate_and_execute_spec(spec, verified_role, query=query)
                is_trivial_count_one = (
                    not spec.group_by
                    and spec.metric == "count"
                    and "**count = 1**" in ans_text
                )
                if not is_trivial_count_one:
                    return {
                        "raw_answer": ans_text,
                        "raw_citations": [citation],
                        "retrieved_chunks": [],
                        "status": "allowed_analytics",
                        "record_history": True,
                    }
            except (AnalyticsAccessError, AnalyticsValidationError, AnalyticsNotFoundError):
                # Fall back to RBAC-filtered RAG instead of refusing outright
                pass

    return _run_rag_tool(
        username=username,
        role=verified_role,
        allowed_depts=allowed_depts,
        query=query,
        search_query=state.get("search_query") or query,
        history=history,
        top_k=top_k,
        is_upload_explain=bool(state.get("is_upload_explain", False)),
        explicit_upload_ask=bool(state.get("explicit_upload_ask", False)),
        client=qclient,
    )


def verify_node(state: FinBotGraphState, config: RunnableConfig) -> FinBotGraphState:
    """Enforce output role filtering, record session history, and emit audit log."""
    import app.rag as rag_mod

    verified_role, allowed_depts, _ = _verified_context(config, state)
    username = state["username"]
    sid = state["session_id"]
    query = state["query"]
    raw_answer = state.get("raw_answer", rag_mod.REFUSAL_MESSAGE)
    raw_citations = state.get("raw_citations") or []
    chunks = state.get("retrieved_chunks") or []
    status = state.get("status", "allowed")

    safe_answer, safe_cites, was_redacted = filter_output_for_role(
        answer=raw_answer,
        citations=raw_citations,
        allowed_departments=allowed_depts,
        refusal_message=rag_mod.REFUSAL_MESSAGE,
    )

    if was_redacted:
        if status == "allowed_analytics":
            status = "denied_analytics"
        elif status == "allowed_general_chat":
            status = "denied_empty"
        elif status not in {"refused_injection", "denied_empty", "denied_analytics"}:
            status = "denied_empty"

    is_general_refusal = (
        status == "allowed_general_chat"
        and safe_answer.strip().rstrip(".") == rag_mod.REFUSAL_MESSAGE.rstrip(".")
    )
    if is_general_refusal:
        status = "denied_empty"

    if state.get("record_history", False):
        rag_mod.get_history_store().append_turn(username, sid, query, safe_answer)

    audit = rag_mod.get_audit_logger()
    audit.log_event(
        username=username,
        role=verified_role,
        session_id=sid,
        query=query,
        sources=[f"{c.department}/{c.source_file}#{c.section}" for c in safe_cites],
        status=status,
        retrieved_count=len(chunks) if chunks else (1 if safe_cites and status == "allowed_analytics" else 0),
    )

    return {
        "answer": safe_answer,
        "sources": safe_cites,
        "status": status,
        "was_redacted": was_redacted,
        "retrieved_chunks": [] if was_redacted else chunks,
    }


@lru_cache(maxsize=1)
def build_finbot_graph() -> Any:
    """Compile the bounded 3-node LangGraph workflow (plan -> tools -> verify)."""
    builder = StateGraph(FinBotGraphState)
    builder.add_node("plan", plan_node)
    builder.add_node("tools", tools_node)
    builder.add_node("verify", verify_node)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", _should_run_tools, {"tools": "tools", "verify": "verify"})
    builder.add_edge("tools", "verify")
    builder.add_edge("verify", END)
    return builder.compile()


def get_graph_diagram_mermaid() -> str:
    """Return Mermaid representation of the compiled FinBot LangGraph workflow."""
    return str(build_finbot_graph().get_graph().draw_mermaid())


def run_finbot_graph(
    *,
    username: str,
    role: str,
    query: str,
    session_id: str,
    top_k: Optional[int] = None,
    client: Any = None,
) -> Dict[str, Any]:
    """Execute one bounded turn through the LangGraph state machine with server-bound RBAC."""
    import app.rag as rag_mod

    allowed_depts = get_allowed_departments(role)
    history = rag_mod.get_history_store().get(username, session_id)

    graph = build_finbot_graph()
    result = graph.invoke(
        {
            "username": username,
            "role": role,
            "allowed_departments": allowed_depts,
            "query": query,
            "session_id": session_id,
            "top_k": top_k,
            "history": history,
        },
        config={
            "configurable": {
                "verified_role": role,
                "allowed_departments": allowed_depts,
                "qdrant_client": client,
            }
        },
    )
    return {
        "answer": result.get("answer", rag_mod.REFUSAL_MESSAGE),
        "sources": result.get("sources", []),
        "role": role,
        "session_id": session_id,
        "retrieved_chunks": result.get("retrieved_chunks", []),
    }
