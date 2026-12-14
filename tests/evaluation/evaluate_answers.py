
import json
from datetime import datetime, timezone
from pathlib import Path

from app.services.retrieval_service import search_local_chunks
from app.services.context_assembly_service import assemble_context
from app.services.answer_generation_service import generate_answer

from tests.evaluation.answer_evaluators import evaluate_answer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "tests"
    / "evaluation"
    / "answer_ground_truth.json"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

TOP_K = 5


def load_dataset():
    """Load answer evaluation ground truth."""

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_case(case, document_id):
    """Execute the existing RAG pipeline and evaluate its answer."""

    question = case["question"]

    # Step 1: Retrieve existing Qdrant chunks.
    retrieved_chunks = search_local_chunks(
        query=question,
        limit=TOP_K,
        document_id=document_id,
    )

    # Step 2: Assemble context using the existing service.
    assembled = assemble_context(retrieved_chunks)

    context = assembled["context"]

    # Step 3: Generate an answer using the existing Gemini service.
    answer = generate_answer(
        question=question,
        context=context,
    )

    # Step 4: Evaluate answer quality.
    evaluation = evaluate_answer(
        question=question,
        answer=answer,
        context=context,
    )

    # Step 5: Check expected behavior.
    expected_behavior = case["expected_behavior"]

    if expected_behavior == "abstain":
        behavior_passed = assembled["insufficient_context"]
    else:
        behavior_passed = not assembled["insufficient_context"]

    return {
        "case_id": case["case_id"],
        "question": question,
        "evaluation_status": case["evaluation_status"],
        "expected_behavior": expected_behavior,
        "behavior_passed": behavior_passed,
        "answer": answer,
        "expected_answer_points": case["expected_answer_points"],
        "retrieved_chunks": len(retrieved_chunks),
        "included_chunks": assembled["included_chunks"],
        "insufficient_context": assembled["insufficient_context"],
        "sources": assembled["sources"],
        "evaluation": evaluation,
    }


def calculate_summary(results):
    """Calculate aggregate answer evaluation metrics."""

    if not results:
        return {
            "evaluated_cases": 0,
            "mean_faithfulness": None,
            "mean_answer_relevance": None,
            "behavior_passed": 0,
            "behavior_failed": 0,
        }

    return {
        "evaluated_cases": len(results),
        "mean_faithfulness": round(
            sum(
                item["evaluation"]["faithfulness"]
                for item in results
            ) / len(results),
            4,
        ),
        "mean_answer_relevance": round(
            sum(
                item["evaluation"]["answer_relevance"]
                for item in results
            ) / len(results),
            4,
        ),
        "behavior_passed": sum(
            item["behavior_passed"] for item in results
        ),
        "behavior_failed": sum(
            not item["behavior_passed"] for item in results
        ),
    }


def main():
    dataset = load_dataset()

    document_id = dataset["document_id"]

    results = []

    print("\nStarting RAG answer evaluation...\n")

    for case in dataset["test_cases"]:

        print(f"Evaluating {case['case_id']}: {case['question']}")

        if case["evaluation_status"] != "provisional":
            print("Skipping case: not marked provisional.")
            continue

        result = evaluate_case(case, document_id)

        results.append(result)

        print(
            f"Faithfulness: "
            f"{result['evaluation']['faithfulness']}"
        )

        print(
            f"Answer relevance: "
            f"{result['evaluation']['answer_relevance']}"
        )

        print(
            f"Behavior passed: "
            f"{result['behavior_passed']}"
        )

        print("-" * 60)

    # Build report.
    report = {
        "evaluation_name": "RAG Answer Quality Evaluation",
        "dataset_name": dataset["dataset_name"],
        "dataset_version": dataset["dataset_version"],
        "evaluation_type": dataset["evaluation_type"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model": "gemini-2.5-flash",
        "top_k": TOP_K,
        "summary": calculate_summary(results),
        "test_case_results": results,
        "notes": [
            "Answer evaluation is separate from retrieval evaluation.",
            "Evaluation cases remain provisional.",
            "Expected answer points are included for human review.",
            "Model-based scores are not independently verified human judgments."
        ],
    }

    # Create reports directory if necessary.
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    report_path = (
        REPORTS_DIR
        / f"answer_evaluation_{timestamp}.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nAnswer evaluation completed.")
    print(f"Report saved: {report_path}")

    print("\nSummary:")
    print(json.dumps(report["summary"], indent=4))


if __name__ == "__main__":
    main()
