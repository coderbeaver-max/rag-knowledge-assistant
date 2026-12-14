
from typing import Any


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("K must be greater than zero")


def precision_at_k(
    retrieved_chunk_ids: list[int],
    expected_relevant_chunk_ids: list[int],
    k: int = 5
) -> float:
    """
    Calculate the proportion of relevant chunks in the top K results.

    Precision@K = Relevant retrieved chunks / K
    """

    _validate_k(k)

    expected = set(expected_relevant_chunk_ids)
    retrieved = retrieved_chunk_ids[:k]

    relevant_count = len(
        set(retrieved).intersection(expected)
    )

    return relevant_count / k


def recall_at_k(
    retrieved_chunk_ids: list[int],
    expected_relevant_chunk_ids: list[int],
    k: int = 5
) -> float:
    """
    Calculate the proportion of all expected relevant chunks
    found in the top K results.

    Recall@K = Relevant retrieved chunks / Total relevant chunks
    """

    _validate_k(k)

    expected = set(expected_relevant_chunk_ids)

    if not expected:
        raise ValueError(
            "Expected relevant chunk IDs cannot be empty"
        )

    retrieved = set(retrieved_chunk_ids[:k])

    relevant_count = len(
        retrieved.intersection(expected)
    )

    return relevant_count / len(expected)


def reciprocal_rank(
    retrieved_chunk_ids: list[int],
    expected_relevant_chunk_ids: list[int]
) -> float:
    """
    Calculate the reciprocal rank of the first relevant result.

    Reciprocal Rank = 1 / Rank of first relevant result.

    Returns 0 when no relevant result is retrieved.
    """

    expected = set(expected_relevant_chunk_ids)

    if not expected:
        raise ValueError(
            "Expected relevant chunk IDs cannot be empty"
        )

    for rank, chunk_id in enumerate(
        retrieved_chunk_ids,
        start=1
    ):
        if chunk_id in expected:
            return 1 / rank

    return 0.0


def evaluate_query(
    retrieved_chunk_ids: list[int],
    expected_relevant_chunk_ids: list[int],
    k: int = 5
) -> dict[str, Any]:
    """
    Calculate all retrieval metrics for one query.
    """

    if not expected_relevant_chunk_ids:
        return {
            "evaluable": False,
            "precision_at_k": None,
            "recall_at_k": None,
            "reciprocal_rank": None
        }

    return {
        "evaluable": True,
        "precision_at_k": precision_at_k(
            retrieved_chunk_ids,
            expected_relevant_chunk_ids,
            k
        ),
        "recall_at_k": recall_at_k(
            retrieved_chunk_ids,
            expected_relevant_chunk_ids,
            k
        ),
        "reciprocal_rank": reciprocal_rank(
            retrieved_chunk_ids,
            expected_relevant_chunk_ids
        )
    }


def aggregate_metrics(
    evaluations: list[dict[str, Any]]
) -> dict[str, Any]:
    """
    Calculate macro-average metrics across evaluable queries.

    Queries without ground truth are excluded.
    """

    valid_results = [
        result
        for result in evaluations
        if result["evaluable"]
    ]

    if not valid_results:
        return {
            "evaluated_queries": 0,
            "excluded_queries": len(evaluations),
            "mean_precision_at_k": None,
            "mean_recall_at_k": None,
            "mean_reciprocal_rank": None
        }

    count = len(valid_results)

    return {
        "evaluated_queries": count,
        "excluded_queries": len(evaluations) - count,
        "mean_precision_at_k": sum(
            result["precision_at_k"]
            for result in valid_results
        ) / count,
        "mean_recall_at_k": sum(
            result["recall_at_k"]
            for result in valid_results
        ) / count,
        "mean_reciprocal_rank": sum(
            result["reciprocal_rank"]
            for result in valid_results
        ) / count
    }
