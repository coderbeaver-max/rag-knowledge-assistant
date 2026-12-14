"""LangGraph orchestration for the document-grounded RAG workflow."""

from __future__ import annotations

from typing import Any, Callable, TypedDict

from langgraph.graph import END, StateGraph


class RAGState(TypedDict, total=False):
    question: str
    limit: int
    document_id: str | None
    chunks: list[dict[str, Any]]
    context_result: dict[str, Any]
    context: str
    sources: list[dict[str, Any]]
    included_chunks: int
    insufficient_context: bool
    answer: str


RetrieveFunction = Callable[..., list[dict[str, Any]]]
AssembleFunction = Callable[[list[dict[str, Any]]], dict[str, Any]]
GenerateFunction = Callable[..., str]


def build_rag_graph(
    retrieve_fn: RetrieveFunction,
    assemble_fn: AssembleFunction,
    generate_fn: GenerateFunction,
):
    """Build a compiled graph with injected services for testability."""

    def retrieve(state: RAGState) -> dict[str, Any]:
        chunks = retrieve_fn(
            query=state["question"],
            limit=state.get("limit", 5),
            document_id=state.get("document_id"),
        )
        return {"chunks": chunks}

    def assemble(state: RAGState) -> dict[str, Any]:
        result = assemble_fn(state.get("chunks", []))
        return {
            "context_result": result,
            "context": result.get("context", ""),
            "sources": result.get("sources", []),
            "included_chunks": result.get("included_chunks", 0),
            "insufficient_context": result.get("insufficient_context", False),
        }

    def generate(state: RAGState) -> dict[str, Any]:
        answer = generate_fn(
            question=state["question"],
            context=state.get("context", ""),
        )
        return {"answer": answer}

    def route_after_assembly(state: RAGState) -> str:
        return "finish" if state.get("insufficient_context") else "generate"

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("assemble_context", assemble)
    graph.add_node("generate_answer", generate)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "assemble_context")
    graph.add_conditional_edges(
        "assemble_context",
        route_after_assembly,
        {"finish": END, "generate": "generate_answer"},
    )
    graph.add_edge("generate_answer", END)
    return graph.compile()


def run_rag_graph(
    *,
    question: str,
    limit: int,
    document_id: str | None,
    retrieve_fn: RetrieveFunction,
    assemble_fn: AssembleFunction,
    generate_fn: GenerateFunction,
) -> RAGState:
    """Execute retrieval, context assembly, and answer generation as a graph."""

    graph = build_rag_graph(retrieve_fn, assemble_fn, generate_fn)
    return graph.invoke(
        {
            "question": question,
            "limit": limit,
            "document_id": document_id,
        }
    )
