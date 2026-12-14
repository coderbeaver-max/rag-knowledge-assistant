from app.services.rag_graph import run_rag_graph


def test_graph_runs_retrieval_context_and_generation():
    calls = []

    def retrieve_fn(**kwargs):
        calls.append(("retrieve", kwargs))
        return [{"content": "The policy requires approval."}]

    def assemble_fn(chunks):
        calls.append(("assemble", len(chunks)))
        return {
            "context": "The policy requires approval.",
            "sources": [{"source_number": 1, "filename": "policy.pdf"}],
            "included_chunks": 1,
            "insufficient_context": False,
        }

    def generate_fn(**kwargs):
        calls.append(("generate", kwargs))
        return "Approval is required [Source 1]."

    result = run_rag_graph(
        question="Is approval required?",
        limit=5,
        document_id=None,
        retrieve_fn=retrieve_fn,
        assemble_fn=assemble_fn,
        generate_fn=generate_fn,
    )

    assert result["answer"] == "Approval is required [Source 1]."
    assert result["sources"][0]["source_number"] == 1
    assert [call[0] for call in calls] == ["retrieve", "assemble", "generate"]


def test_graph_skips_generation_when_context_is_insufficient():
    def retrieve_fn(**kwargs):
        return []

    def assemble_fn(chunks):
        return {
            "context": "",
            "sources": [],
            "included_chunks": 0,
            "insufficient_context": True,
        }

    def generate_fn(**kwargs):
        raise AssertionError("Generation must be skipped without context")

    result = run_rag_graph(
        question="What does the document say?",
        limit=5,
        document_id=None,
        retrieve_fn=retrieve_fn,
        assemble_fn=assemble_fn,
        generate_fn=generate_fn,
    )

    assert result["insufficient_context"] is True
    assert "answer" not in result
