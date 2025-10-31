from __future__ import annotations

import os
from functools import lru_cache
from typing import Iterable

from openai import OpenAI, OpenAIError


CAUTION_SENTENCE = "Self-medicating can be dangerous and lead to several complications and poor health. Please, contact your physician."


class GenAIUnavailableError(RuntimeError):
    """Raised when the language model cannot be used (missing config or API failure)."""


def _comma_join(tokens: Iterable[str]) -> str:
    return ", ".join(tokens)


@lru_cache(maxsize=1)
def _get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise GenAIUnavailableError("OPENAI_API_KEY environment variable is not set")
    return OpenAI(api_key=api_key)


def generate_drug_summary(
    *,
    drug_name: str,
    article_url: str,
    top_tokens: list[str],
    summary_text: str,
) -> str:
    """Return a concise, patient-friendly overview for the medication."""

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    client = _get_client()

    system_prompt = (
        "You are a licensed clinical writer. Using only the provided material, craft a natural, "
        "reassuring explanation (2-3 sentences) that covers what the medication generally treats, "
        "how it supports patients, and notable cautions mentioned. Keep the tone warm but factual, "
        "avoid speculation or new claims, and finish with the exact sentence: "
        f'"{CAUTION_SENTENCE}"'
    )

    trimmed_summary = summary_text.strip().replace("\n", " ")[:1200]
    top_terms = _comma_join(top_tokens)

    user_prompt = (
        f"Medication: {drug_name}\n"
        f"Reference URL: {article_url}\n"
        f"Important keywords (optional context): {top_terms or 'n/a'}\n"
        f"Authoritative summary excerpt: {trimmed_summary or 'No summary available.'}"
    )

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.4,
            max_tokens=200,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except OpenAIError as exc:
        raise GenAIUnavailableError("OpenAI API error") from exc

    message = (response.choices[0].message.content or "").strip()
    if not message:
        raise GenAIUnavailableError("Empty response from OpenAI")
    if CAUTION_SENTENCE not in message:
        message = message.rstrip().rstrip(".")
        if message:
            message += ". " + CAUTION_SENTENCE
        else:
            message = CAUTION_SENTENCE
    return message
