
import json
import os
from typing import Any

from google import genai
from google.genai import types


MODEL_NAME = "gemini-2.5-flash"

_client = None


def get_client():
    """Initialize the Gemini client once and reuse it."""

    global _client

    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        _client = genai.Client(api_key=api_key)

    return _client


def parse_evaluator_response(response_text: str) -> dict:
    """
    Extract a JSON object from Gemini's response.

    Handles:
    - Plain JSON
    - JSON inside Markdown code fences
    - Additional text surrounding the JSON object
    """

    if not response_text or not response_text.strip():
        raise RuntimeError("Gemini returned an empty response.")

    # First, try parsing the complete response.
    try:
        result = json.loads(response_text)

        if isinstance(result, dict):
            return result

    except json.JSONDecodeError:
        pass

    # Handle Markdown fences or additional text around JSON.
    decoder = json.JSONDecoder()

    for index, character in enumerate(response_text):

        if character == "{":

            try:
                result, _ = decoder.raw_decode(
                    response_text[index:]
                )

                if isinstance(result, dict):
                    return result

            except json.JSONDecodeError:
                continue

    raise RuntimeError(
        f"Gemini did not return a valid JSON object. "
        f"Raw response: {response_text!r}"
    )


def validate_evaluator_result(
    result: dict,
) -> dict[str, Any]:
    """Validate the evaluator's JSON response."""

    required_fields = {
        "faithfulness",
        "answer_relevance",
        "faithfulness_reason",
        "answer_relevance_reason",
        "grounded",
    }

    if not required_fields.issubset(result):
        missing_fields = required_fields - set(result.keys())

        raise RuntimeError(
            f"Evaluator response is missing fields: {missing_fields}"
        )

    for field in ("faithfulness", "answer_relevance"):

        score = result[field]

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0 <= score <= 1
        ):
            raise RuntimeError(
                f"Invalid evaluator score: {field}"
            )

    if not isinstance(result["faithfulness_reason"], str):
        raise RuntimeError(
            "Invalid faithfulness_reason value."
        )

    if not isinstance(result["answer_relevance_reason"], str):
        raise RuntimeError(
            "Invalid answer_relevance_reason value."
        )

    if not isinstance(result["grounded"], bool):
        raise RuntimeError(
            "Invalid grounded value."
        )

    return result


def evaluate_answer(
    question: str,
    answer: str,
    context: str,
) -> dict[str, Any]:
    """
    Evaluate faithfulness and answer relevance using Gemini.

    Faithfulness:
        Measures whether factual claims are supported by context.

    Answer relevance:
        Measures whether the answer addresses the question.

    Returns:
        Evaluation scores and explanations.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer cannot be empty.")

    if not isinstance(context, str):
        raise ValueError("Context must be a string.")

    # No context means the answer cannot be verified as grounded.
    if not context.strip():

        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "faithfulness_reason": "No context was provided.",
            "answer_relevance_reason": "No context was provided.",
            "grounded": False,
        }

    prompt = f"""
You are an evaluator for a Retrieval-Augmented Generation (RAG) system.

Evaluate the generated answer using ONLY the supplied context.

USER QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}

EVALUATION CRITERIA:

1. Faithfulness:
Score from 0 to 1.

- 1.0: All factual claims are supported by the context.
- 0.5: Some claims are supported, but others are unsupported.
- 0.0: The answer is unsupported or contradicts the context.

2. Answer relevance:
Score from 0 to 1.

- 1.0: Directly and completely addresses the question.
- 0.5: Partially addresses the question.
- 0.0: Does not address the question.

Additional rules:

- Do not use outside knowledge.
- Do not invent facts.
- Do not penalize an answer for explicitly acknowledging missing information.
- Distinguish planned work from completed implementation.
- The grounded field should be true only when the factual claims
  in the answer are supported by the supplied context.

Return ONLY a valid JSON object in this structure:

{{
    "faithfulness": 0.0,
    "answer_relevance": 0.0,
    "faithfulness_reason": "Explanation",
    "answer_relevance_reason": "Explanation",
    "grounded": true
}}
"""

    response = get_client().models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
        ),
    )

    if not response.text:
        raise RuntimeError(
            "The Gemini evaluator returned an empty response."
        )

    # Parse Gemini response.
    result = parse_evaluator_response(response.text)

    # Validate returned scores and fields.
    result = validate_evaluator_result(result)

    return result
