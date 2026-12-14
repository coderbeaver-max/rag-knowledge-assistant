
import json
from pathlib import Path
from datetime import datetime, timezone

from app.services.retrieval_service import search_local_chunks
from tests.evaluation.metrics import (
    evaluate_query,
    aggregate_metrics
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "tests"
    / "evaluation"
    / "ground_truth.json"
)

REPORT_DIRECTORY = PROJECT_ROOT / "reports"

# Never overwrite the original retrieval baseline.
REPORT_PATH = REPORT_DIRECTORY / "retrieval_evaluation_v2.json"

TOP_K = 5


def load_dataset() -> dict:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def retrieve_case(test_case: dict, document_id: str) -> dict:
    """Retrieve and evaluate one ground-truth test case."""

    case_id = test_case["case_id"]
    topic = test_case["topic"]
    query = test_case["query"]

    expected_ids = test_case.get(
        "expected_relevant_chunk_ids", []
    )

    evaluation_status = test_case.get(
        "evaluation_status",
        "not_evaluable"
    )

    print(f"\nCase: {case_id}")
    print(f"Topic: {topic}")
    print(f"Query: {query}")
    print(f"Ground-truth status: {evaluation_status}")

    # Cases without established source evidence are not evaluated.
    if evaluation_status == "not_evaluable" or not expected_ids:
        print("Result: EXCLUDED - Ground truth unavailable")

        return {
            "case_id": case_id,
            "topic": topic,
            "status": "excluded",
            "reason": test_case.get(
                "reason",
                "No confirmed expected relevant chunks"
            ),
            "retrieved_chunk_ids": [],
            "retrieved_results": [],
            "expected_relevant_chunk_ids": expected_ids,
            "metrics": None
        }

    if evaluation_status not in {
        "evaluable",
        "provisionally_evaluable"
    }:
        print("Result: EXCLUDED - Unknown evaluation status")

        return {
            "case_id": case_id,
            "topic": topic,
            "status": "excluded",
            "reason": f"Unsupported evaluation status: {evaluation_status}",
            "retrieved_chunk_ids": [],
            "retrieved_results": [],
            "expected_relevant_chunk_ids": expected_ids,
            "metrics": None
        }

    # Retrieve actual results from Qdrant.
    results = search_local_chunks(
        query=query,
        limit=TOP_K,
        document_id=document_id
    )

    retrieved_ids = [
        result["chunk_id"]
        for result in results
    ]

    metrics = evaluate_query(
        retrieved_chunk_ids=retrieved_ids,
        expected_relevant_chunk_ids=expected_ids,
        k=TOP_K
    )

    print(f"Retrieved chunks: {retrieved_ids}")
    print(f"Expected chunks: {expected_ids}")
    print(f"Precision@{TOP_K}: {metrics['precision_at_k']:.4f}")
    print(f"Recall@{TOP_K}: {metrics['recall_at_k']:.4f}")
    print(f"MRR: {metrics['reciprocal_rank']:.4f}")

    return {
        "case_id": case_id,
        "topic": topic,
        "status": evaluation_status,
        "source_coverage": test_case.get("source_coverage"),
        "retrieved_chunk_ids": retrieved_ids,
        "retrieved_results": [
            {
                "chunk_id": result["chunk_id"],
                "score": result["score"],
                "filename": result["filename"],
                "start_index": result["start_index"],
                "content": result["content"]
            }
            for result in results
        ],
        "expected_relevant_chunk_ids": expected_ids,
        "metrics": metrics
    }


def evaluate_dataset() -> dict:
    dataset = load_dataset()

    document_id = dataset["document_id"]
    evaluations = []

    print("\nRAG RETRIEVAL EVALUATION")
    print("=" * 70)

    for test_case in dataset["test_cases"]:
        result = retrieve_case(
            test_case=test_case,
            document_id=document_id
        )

        evaluations.append(result)

    # Confirmed judgments contribute to the official aggregate.
    confirmed_metrics = [
        item["metrics"]
        for item in evaluations
        if item["status"] == "evaluable"
        and item["metrics"] is not None
    ]

    # Provisional judgments are reported separately.
    provisional_metrics = [
        item["metrics"]
        for item in evaluations
        if item["status"] == "provisionally_evaluable"
        and item["metrics"] is not None
    ]

    excluded_count = sum(
        1 for item in evaluations
        if item["status"] == "excluded"
    )

    confirmed_aggregate = aggregate_metrics(
        confirmed_metrics
    )

    provisional_aggregate = aggregate_metrics(
        provisional_metrics
    )

    report = {
        "dataset_name": dataset["dataset_name"],
        "dataset_version": dataset["dataset_version"],
        "document_id": document_id,
        "collection_name": dataset["collection_name"],
        "embedding_model": dataset["embedding_model"],
        "top_k": TOP_K,
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "evaluation_policy": {
            "confirmed_cases": "Included in official aggregate metrics",
            "provisional_cases": "Reported separately; not treated as confirmed ground truth",
            "not_evaluable_cases": "Excluded because source evidence is insufficient"
        },
        "summary": {
            "total_cases": len(evaluations),
            "confirmed_cases": len(confirmed_metrics),
            "provisional_cases": len(provisional_metrics),
            "excluded_cases": excluded_count
        },
        "confirmed_aggregate_metrics": confirmed_aggregate,
        "provisional_aggregate_metrics": provisional_aggregate,
        "test_case_results": evaluations
    }

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    print(json.dumps(report["summary"], indent=4))

    print("\nCONFIRMED METRICS")
    print(json.dumps(confirmed_aggregate, indent=4))

    print("\nPROVISIONAL METRICS")
    print(json.dumps(provisional_aggregate, indent=4))

    print(f"\nReport saved to: {REPORT_PATH}")

    return report


if __name__ == "__main__":
    evaluate_dataset()
