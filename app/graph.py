"""LangGraph stateful workflow orchestrating RAG, extraction, comparison, and verification."""

from __future__ import annotations

import json
import re
from typing import Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from app.vector_store import PaperVectorStore, RetrievedChunk

TaskType = Literal["qa", "summarize", "extract", "compare"]

COMPARISON_DIMENSIONS: tuple[str, ...] = (
    "objectives",
    "methods",
    "datasets",
    "evaluation_metrics",
    "findings",
    "limitations",
)

EXTRACTION_FIELDS: tuple[str, ...] = (
    "research_problem",
    "objectives",
    "methodology",
    "dataset",
    "results",
    "limitations",
    "future_work",
)


class AssistantState(TypedDict, total=False):
    """State passed across LangGraph workflow nodes."""

    task: TaskType
    query: str
    paper_ids: list[str]
    chat_history: list[dict[str, str]]
    top_k: int
    retrieved_chunks: list[dict[str, Any]]
    paper_extracts: dict[str, dict[str, Any]]
    draft_answer: str
    structured_output: dict[str, Any] | None
    verification: dict[str, Any]
    final_answer: str
    citations: list[dict[str, Any]]
    trace: list[dict[str, str]]
    error: str | None


def _add_trace(
    state: AssistantState,
    node: str,
    status: str,
    detail: str,
) -> list[dict[str, str]]:
    trace = list(state.get("trace") or [])
    trace.append({"node": node, "status": status, "detail": detail})
    return trace


def _format_chunks_for_prompt(chunks: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] Source: {ch['paper_title']} ({ch['filename']}, p. {ch['page']})\n"
            f"{ch['content']}"
        )
    return "\n\n---\n\n".join(blocks)


def _format_history_for_prompt(history: list[dict[str, str]]) -> str:
    if not history:
        return "None"
    recent = history[-6:]
    lines = []
    for turn in recent:
        role = turn.get("role", "user").capitalize()
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "None"


def _parse_json_payload(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _build_citations(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for chunk in chunks:
        key = (chunk.paper_id, chunk.page, chunk.chunk_index)
        if key in seen:
            continue
        seen.add(key)
        snippet = chunk.content.strip().replace("\n", " ")
        if len(snippet) > 260:
            snippet = snippet[:257].rstrip() + "..."
        citations.append(
            {
                "paper_id": chunk.paper_id,
                "paper_title": chunk.paper_title,
                "filename": chunk.filename,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "score": round(float(chunk.score), 4),
                "snippet": snippet,
            }
        )
    return citations


def _render_extraction_markdown(data: dict[str, Any], paper_titles: list[str]) -> str:
    lines = [f"### Structured Information Extraction ({', '.join(paper_titles)})", ""]
    explicit = data.get("explicitly_stated") or {}
    inferred = data.get("model_inferred") or {}

    for field_name in EXTRACTION_FIELDS:
        label = field_name.replace("_", " ").title()
        exp_val = explicit.get(field_name) or "Not explicitly stated in retrieved excerpts."
        inf_val = inferred.get(field_name) or "No additional inference."
        lines.append(f"#### {label}")
        lines.append(f"- **Explicitly Stated:** {exp_val}")
        lines.append(f"- **Model Inferred:** {inf_val}")
        lines.append("")
    return "\n".join(lines).strip()


def _render_comparison_markdown(
    comparison: dict[str, Any],
    paper_titles_by_id: dict[str, str],
) -> str:
    ordered_ids = [pid for pid in paper_titles_by_id]
    headers = ["Dimension"] + [paper_titles_by_id[pid] for pid in ordered_ids]
    lines = [
        "### Multi-Paper Comparison",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    matrix = comparison.get("matrix") or {}
    for dim in COMPARISON_DIMENSIONS:
        dim_row = matrix.get(dim) or {}
        cells = [dim.replace("_", " ").title()]
        for pid in ordered_ids:
            title = paper_titles_by_id[pid]
            val = dim_row.get(pid) or dim_row.get(title) or "Not specified in retrieved excerpts"
            cells.append(str(val).replace("\n", " ").replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")

    synthesis = (comparison.get("synthesis") or "").strip()
    if synthesis:
        lines.extend(["", "### Synthesis", synthesis])

    similarities = comparison.get("key_similarities") or []
    if similarities:
        lines.extend(["", "### Key Similarities"])
        lines.extend(f"- {item}" for item in similarities)

    differences = comparison.get("key_differences") or []
    if differences:
        lines.extend(["", "### Key Differences"])
        lines.extend(f"- {item}" for item in differences)

    return "\n".join(lines).strip()


def build_research_graph(vector_store: PaperVectorStore, llm: BaseChatModel):
    """Compile and return the LangGraph workflow for the Research Paper Assistant."""

    def validate_request(state: AssistantState) -> AssistantState:
        task = state.get("task", "qa")
        query = (state.get("query") or "").strip()
        all_papers = {p.paper_id: p for p in vector_store.list_papers()}

        if not all_papers:
            return {
                "error": "No research papers are currently indexed. Please upload at least one PDF first.",
                "trace": _add_trace(
                    state, "validate_request", "failed", "No indexed papers available."
                ),
            }

        requested_ids = state.get("paper_ids") or list(all_papers.keys())
        valid_ids = [pid for pid in requested_ids if pid in all_papers]
        if not valid_ids:
            return {
                "error": "None of the selected paper IDs were found in the index.",
                "trace": _add_trace(
                    state, "validate_request", "failed", "Selected paper IDs not found."
                ),
            }

        if task == "compare" and len(valid_ids) < 2:
            return {
                "error": "Multi-paper comparison requires at least 2 selected papers.",
                "trace": _add_trace(
                    state, "validate_request", "failed", "Fewer than 2 papers selected for comparison."
                ),
            }

        if task == "qa" and not query:
            return {
                "error": "Please enter a question for the Q&A workflow.",
                "trace": _add_trace(state, "validate_request", "failed", "Empty Q&A query."),
            }

        return {
            "paper_ids": valid_ids,
            "query": query,
            "top_k": int(state.get("top_k") or 6),
            "error": None,
            "trace": _add_trace(
                state,
                "validate_request",
                "completed",
                f"Validated task='{task}' across {len(valid_ids)} paper(s).",
            ),
        }

    def route_after_validation(state: AssistantState) -> str:
        return "format_output" if state.get("error") else "retrieve_context"

    def retrieve_context(state: AssistantState) -> AssistantState:
        task = state["task"]
        paper_ids = state["paper_ids"]
        query = state.get("query", "")
        top_k = state.get("top_k", 6)

        chunks: list[RetrievedChunk] = []
        if task == "qa":
            chunks = vector_store.similarity_search(query, paper_ids=paper_ids, k=top_k)
        elif task in ("summarize", "extract"):
            per_paper_budget = max(4, min(10, (top_k + 4) // max(1, len(paper_ids))))
            for pid in paper_ids:
                chunks.extend(
                    vector_store.get_representative_chunks(
                        pid,
                        max_chunks=per_paper_budget,
                        query_hint=query or None,
                    )
                )
        elif task == "compare":
            compare_query = (
                query
                or "research objectives methodology datasets evaluation metrics findings limitations"
            )
            chunks = vector_store.retrieve_balanced_per_paper(
                compare_query,
                paper_ids=paper_ids,
                k_per_paper=max(4, min(6, top_k)),
            )

        serialized = [c.to_dict() for c in chunks]
        citations = _build_citations(chunks)

        if not serialized:
            return {
                "retrieved_chunks": [],
                "citations": [],
                "error": (
                    "The supplied documents did not yield any matching passages for this request."
                ),
                "trace": _add_trace(
                    state, "retrieve_context", "completed", "0 chunks retrieved from FAISS."
                ),
            }

        return {
            "retrieved_chunks": serialized,
            "citations": citations,
            "trace": _add_trace(
                state,
                "retrieve_context",
                "completed",
                f"Retrieved {len(serialized)} chunk(s) from FAISS across {len(paper_ids)} paper(s).",
            ),
        }

    def route_after_retrieval(state: AssistantState) -> str:
        if state.get("error"):
            return "format_output"
        if state.get("task") == "compare":
            return "extract_per_paper"
        return "generate_response"

    def extract_per_paper(state: AssistantState) -> AssistantState:
        chunks = state.get("retrieved_chunks") or []
        by_paper: dict[str, list[dict[str, Any]]] = {}
        for ch in chunks:
            by_paper.setdefault(ch["paper_id"], []).append(ch)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an academic research analyst. Extract information ONLY for the single "
                    "paper provided below. Keep source identity strictly attached and cite page "
                    "numbers like [p. 3]. If a field is not supported by the excerpts, write "
                    "\"Not specified in retrieved excerpts\". Return valid JSON with keys: "
                    "objectives, methods, datasets, evaluation_metrics, findings, limitations.",
                ),
                (
                    "human",
                    "Paper Title: {paper_title}\nFocus (optional): {focus}\n\n"
                    "Excerpts:\n{context}\n\nReturn JSON only.",
                ),
            ]
        )
        chain = prompt | llm

        extracts: dict[str, dict[str, Any]] = {}
        for pid in state["paper_ids"]:
            paper_chunks = by_paper.get(pid, [])
            record = vector_store.get_paper(pid)
            title = record.title if record else (paper_chunks[0]["paper_title"] if paper_chunks else pid)
            if not paper_chunks:
                extracts[pid] = {
                    "paper_title": title,
                    **{dim: "Not specified in retrieved excerpts" for dim in COMPARISON_DIMENSIONS},
                }
                continue

            raw = chain.invoke(
                {
                    "paper_title": title,
                    "focus": state.get("query") or "Comprehensive paper comparison",
                    "context": _format_chunks_for_prompt(paper_chunks),
                }
            )
            parsed = _parse_json_payload(str(raw.content))
            if parsed is None:
                parsed = {dim: str(raw.content).strip() for dim in COMPARISON_DIMENSIONS[:1]}
            extracts[pid] = {
                "paper_title": title,
                **{
                    dim: parsed.get(dim, "Not specified in retrieved excerpts")
                    for dim in COMPARISON_DIMENSIONS
                },
            }

        return {
            "paper_extracts": extracts,
            "trace": _add_trace(
                state,
                "extract_per_paper",
                "completed",
                f"Extracted source-isolated profiles for {len(extracts)} paper(s).",
            ),
        }

    def generate_response(state: AssistantState) -> AssistantState:
        task = state["task"]
        chunks = state.get("retrieved_chunks") or []
        context_text = _format_chunks_for_prompt(chunks)

        if task == "qa":
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are a precise research paper assistant. Answer the user's question "
                        "using ONLY the retrieved paper excerpts below.\n"
                        "Rules:\n"
                        "1. Cite sources inline as [Paper Title, p. X] for every key claim.\n"
                        "2. If the supplied excerpts do not contain enough information to answer "
                        "part or all of the question, state that clearly instead of guessing.\n"
                        "3. Distinguish clearly between multiple papers when more than one is cited.",
                    ),
                    (
                        "human",
                        "Conversation History:\n{history}\n\n"
                        "Retrieved Paper Excerpts:\n{context}\n\n"
                        "Question: {question}",
                    ),
                ]
            )
            response = (prompt | llm).invoke(
                {
                    "history": _format_history_for_prompt(state.get("chat_history") or []),
                    "context": context_text,
                    "question": state["query"],
                }
            )
            return {
                "draft_answer": str(response.content).strip(),
                "structured_output": None,
                "trace": _add_trace(
                    state, "generate_response", "completed", "Generated grounded Q&A response."
                ),
            }

        if task == "summarize":
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are an expert academic summariser. Produce a clear, concise summary "
                        "of the selected research paper(s) grounded strictly in the provided excerpts. "
                        "Include sections for: **Research Problem**, **Objectives**, **Methodology**, "
                        "**Datasets**, **Key Findings**, **Limitations**, and **Future Work**. "
                        "Cite page numbers as [Paper Title, p. X]. Note explicitly if any section "
                        "is not covered in the retrieved excerpts.",
                    ),
                    (
                        "human",
                        "Additional Focus (optional): {focus}\n\nExcerpts:\n{context}",
                    ),
                ]
            )
            response = (prompt | llm).invoke(
                {
                    "focus": state.get("query") or "General overview",
                    "context": context_text,
                }
            )
            return {
                "draft_answer": str(response.content).strip(),
                "structured_output": None,
                "trace": _add_trace(
                    state, "generate_response", "completed", "Generated structured paper summary."
                ),
            }

        if task == "extract":
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Extract structured academic information from the provided excerpts. "
                        "You MUST preserve the distinction between what the paper explicitly states "
                        "and what the model infers.\n"
                        "Return ONLY valid JSON with this structure:\n"
                        "{{\n"
                        '  "explicitly_stated": {{\n'
                        '    "research_problem": "...",\n'
                        '    "objectives": "...",\n'
                        '    "methodology": "...",\n'
                        '    "dataset": "...",\n'
                        '    "results": "...",\n'
                        '    "limitations": "...",\n'
                        '    "future_work": "..."\n'
                        "  }},\n"
                        '  "model_inferred": {{\n'
                        '    "research_problem": "...",\n'
                        '    "objectives": "...",\n'
                        '    "methodology": "...",\n'
                        '    "dataset": "...",\n'
                        '    "results": "...",\n'
                        '    "limitations": "...",\n'
                        '    "future_work": "..."\n'
                        "  }}\n"
                        "}}\n"
                        "Cite pages like [p. X] inside values. Use \"Not explicitly stated in "
                        "retrieved excerpts.\" when absent.",
                    ),
                    (
                        "human",
                        "Focus (optional): {focus}\n\nExcerpts:\n{context}\n\nReturn JSON only.",
                    ),
                ]
            )
            raw = (prompt | llm).invoke(
                {
                    "focus": state.get("query") or "Full structured extraction",
                    "context": context_text,
                }
            )
            raw_text = str(raw.content).strip()
            parsed = _parse_json_payload(raw_text)
            paper_titles = [
                (vector_store.get_paper(pid).title if vector_store.get_paper(pid) else pid)
                for pid in state["paper_ids"]
            ]
            if parsed:
                rendered = _render_extraction_markdown(parsed, paper_titles)
                structured = {"type": "extraction", "papers": paper_titles, **parsed}
            else:
                rendered = raw_text
                structured = None
            return {
                "draft_answer": rendered,
                "structured_output": structured,
                "trace": _add_trace(
                    state,
                    "generate_response",
                    "completed",
                    "Generated structured extraction separating explicit vs inferred claims.",
                ),
            }

        # task == "compare"
        extracts = state.get("paper_extracts") or {}
        paper_titles_by_id = {
            pid: extracts.get(pid, {}).get(
                "paper_title",
                vector_store.get_paper(pid).title if vector_store.get_paper(pid) else pid,
            )
            for pid in state["paper_ids"]
        }
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are comparing multiple research papers. Keep the source identity attached "
                    "to every point and NEVER mix claims between papers.\n"
                    "Return ONLY valid JSON with keys:\n"
                    "- \"matrix\": object mapping each dimension "
                    "(objectives, methods, datasets, evaluation_metrics, findings, limitations) "
                    "to an object keyed by paper_id with concise cited findings.\n"
                    "- \"synthesis\": 1-2 paragraph comparative synthesis citing paper titles and pages.\n"
                    "- \"key_similarities\": array of strings.\n"
                    "- \"key_differences\": array of strings.",
                ),
                (
                    "human",
                    "Comparison Focus (optional): {focus}\n\n"
                    "Paper IDs and Titles:\n{paper_map}\n\n"
                    "Per-Paper Source-Isolated Extracts:\n{extracts_json}\n\n"
                    "Return JSON only.",
                ),
            ]
        )
        raw = (prompt | llm).invoke(
            {
                "focus": state.get("query") or "General multi-paper comparison",
                "paper_map": json.dumps(paper_titles_by_id, indent=2),
                "extracts_json": json.dumps(extracts, indent=2),
            }
        )
        raw_text = str(raw.content).strip()
        parsed = _parse_json_payload(raw_text)
        if parsed and "matrix" in parsed:
            rendered = _render_comparison_markdown(parsed, paper_titles_by_id)
            structured = {
                "type": "comparison",
                "papers": [
                    {"paper_id": pid, "paper_title": title}
                    for pid, title in paper_titles_by_id.items()
                ],
                "dimensions": list(COMPARISON_DIMENSIONS),
                **parsed,
            }
        else:
            rendered = raw_text
            structured = None

        return {
            "draft_answer": rendered,
            "structured_output": structured,
            "trace": _add_trace(
                state,
                "generate_response",
                "completed",
                f"Synthesized multi-paper comparison across {len(paper_titles_by_id)} papers.",
            ),
        }

    def verify_grounding(state: AssistantState) -> AssistantState:
        draft = (state.get("draft_answer") or "").strip()
        citations = state.get("citations") or []

        valid_pages = {c["page"] for c in citations}
        cited_pages = {
            int(match) for match in re.findall(r"(?:p\.|page)\s*(\d+)", draft, flags=re.IGNORECASE)
        }
        matched_pages = sorted(cited_pages & valid_pages)
        unmatched_pages = sorted(cited_pages - valid_pages)

        insufficient_phrases = (
            "do not contain enough information",
            "does not contain enough information",
            "not specified in retrieved excerpts",
            "not explicitly stated",
            "insufficient information",
        )
        insufficient_flag = any(phrase in draft.lower() for phrase in insufficient_phrases)

        if unmatched_pages:
            status = "warning"
            note = (
                f"Cited page(s) {unmatched_pages} were not among retrieved context pages "
                f"{sorted(valid_pages)}; verify against source snippets."
            )
        elif matched_pages:
            status = "verified"
            note = f"Verified {len(matched_pages)} cited page reference(s) against retrieved chunks."
        elif citations:
            status = "partial"
            note = "Response generated from retrieved chunks without explicit page tags."
        else:
            status = "ungrounded"
            note = "No source chunks were available to verify claims."

        verification = {
            "status": status,
            "matched_pages": matched_pages,
            "unmatched_pages": unmatched_pages,
            "insufficient_context_detected": insufficient_flag,
            "source_count": len({c["paper_id"] for c in citations}),
            "chunk_count": len(citations),
            "note": note,
        }

        return {
            "verification": verification,
            "trace": _add_trace(state, "verify_grounding", "completed", note),
        }

    def format_output(state: AssistantState) -> AssistantState:
        if state.get("error"):
            final_text = state["error"]
            verification = {
                "status": "ungrounded",
                "matched_pages": [],
                "unmatched_pages": [],
                "insufficient_context_detected": True,
                "source_count": 0,
                "chunk_count": 0,
                "note": final_text,
            }
        else:
            final_text = (state.get("draft_answer") or "").strip()
            verification = state.get("verification") or {}

        return {
            "final_answer": final_text,
            "verification": verification,
            "trace": _add_trace(
                state, "format_output", "completed", "Prepared final response and citation payload."
            ),
        }

    graph = StateGraph(AssistantState)
    graph.add_node("validate_request", validate_request)
    graph.add_node("retrieve_context", retrieve_context)
    graph.add_node("extract_per_paper", extract_per_paper)
    graph.add_node("generate_response", generate_response)
    graph.add_node("verify_grounding", verify_grounding)
    graph.add_node("format_output", format_output)

    graph.add_edge(START, "validate_request")
    graph.add_conditional_edges(
        "validate_request",
        route_after_validation,
        {
            "retrieve_context": "retrieve_context",
            "format_output": "format_output",
        },
    )
    graph.add_conditional_edges(
        "retrieve_context",
        route_after_retrieval,
        {
            "extract_per_paper": "extract_per_paper",
            "generate_response": "generate_response",
            "format_output": "format_output",
        },
    )
    graph.add_edge("extract_per_paper", "generate_response")
    graph.add_edge("generate_response", "verify_grounding")
    graph.add_edge("verify_grounding", "format_output")
    graph.add_edge("format_output", END)

    return graph.compile()
