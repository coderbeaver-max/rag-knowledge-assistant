
import os
import logging
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

logger = logging.getLogger(__name__)

MODEL_NAME = "gemini-2.5-flash"
MAX_OUTPUT_TOKENS = 1024
TEMPERATURE = 0.2

ABSTENTION_ANSWER = (
    "I don't have enough information in the provided "
    "documents to answer that question."
)


@lru_cache(maxsize=1)
def get_gemini_model() -> ChatGoogleGenerativeAI:
    """Create and cache the LangChain Gemini chat model."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=api_key,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )


def build_prompt(question: str, context: str) -> str:
    return f"""
You are a document-grounded RAG knowledge assistant.

Answer the user's question using ONLY the supplied document context.

GROUNDING RULES:

1. Use only facts explicitly supported by the context.
2. Never invent facts or implementation details.
3. Distinguish implemented features from planned features.
4. If evidence is insufficient, explicitly abstain.
5. If only part of a question is supported, answer that part
   and clearly identify what cannot be established.
6. Answer directly and preserve important technical details.

CITATION RULES:

1. Every factual claim about the documents must have a citation.
2. Use exactly this format: [Source 1], [Source 2].
3. Only cite source numbers present in the context.
4. Put citations immediately after supported statements.
5. Never invent source numbers.
6. If no source supports an answer, abstain.

If evidence is insufficient, clearly state:
"{ABSTENTION_ANSWER}"

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

GROUNDED ANSWER:
""".strip()


def validate_generation_inputs(
    question: str,
    context: str,
) -> None:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(context, str):
        raise TypeError("Context must be a string.")


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict):
                text_value = block.get("text")

                if isinstance(text_value, str):
                    text_parts.append(text_value)

        return "".join(text_parts)

    return ""


def generate_answer(question: str, context: str) -> str:
    validate_generation_inputs(question, context)

    if not context.strip():
        return ABSTENTION_ANSWER

    try:
        logger.info(
            "Generating answer using LangChain model: %s",
            MODEL_NAME,
        )

        model = get_gemini_model()

        response = model.invoke(
            build_prompt(question, context)
        )

        answer = _extract_text(response.content).strip()

        if not answer:
            raise RuntimeError("Gemini returned an empty response.")

        return answer

    except Exception as exc:
        logger.exception("LangChain Gemini answer generation failed")

        raise RuntimeError(
            "Answer generation failed. Please try again later."
        ) from exc


def generate_answer_stream(
    question: str,
    context: str,
) -> Iterator[str]:
    validate_generation_inputs(question, context)

    if not context.strip():
        yield ABSTENTION_ANSWER
        return

    try:
        logger.info(
            "Starting LangChain Gemini streaming using model: %s",
            MODEL_NAME,
        )

        model = get_gemini_model()

        response_stream = model.stream(
            build_prompt(question, context)
        )

        received_content = False

        for chunk in response_stream:
            text = _extract_text(chunk.content)

            if text:
                received_content = True
                yield text

        if not received_content:
            raise RuntimeError(
                "Gemini streaming returned an empty response."
            )

    except Exception as exc:
        logger.exception("LangChain Gemini streaming failed")

        raise RuntimeError(
            "Streaming answer generation failed. Please try again later."
        ) from exc
