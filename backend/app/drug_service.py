from __future__ import annotations

import html
import re
from typing import Iterable, List, Sequence

import logging

import requests

from utils.utils import choose_best_entry, strip_query, tokenize, tfidf_top_terms

from .genai import CAUTION_SENTENCE, GenAIUnavailableError, generate_drug_summary


logger = logging.getLogger(__name__)


def _filter_keywords(drug_name: str, tokens: list[str]) -> list[str]:
    """Remove duplicates and the drug name itself from keyword suggestions."""
    filtered = []
    seen = set()
    drug_lc = drug_name.lower()
    for token in tokens:
        token_lc = token.lower()
        if token_lc == drug_lc:
            continue
        if token_lc in seen:
            continue
        seen.add(token_lc)
        filtered.append(token)
    return filtered


def _fallback_description(name: str, summary_text: str, keywords: list[str]) -> str:
    text = summary_text.strip()
    if text:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        excerpt = " ".join(sentences[:2]).strip()
        if excerpt:
            return f"{excerpt} {CAUTION_SENTENCE}"
    if keywords:
        joined = ", ".join(keywords)
        return f"{name} is commonly discussed alongside {joined}. {CAUTION_SENTENCE}"
    return f"Limited information is available for {name}. {CAUTION_SENTENCE}"


RXNORM_FIND = "https://rxnav.nlm.nih.gov/REST/rxcui.json"
MPL_SERVICE = "https://connect.medlineplus.gov/service"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "rxnorm-medlineplus-tfidf/0.1"})
TIMEOUT = 15


class DrugInfoError(RuntimeError):
    """Raised when an upstream call fails to produce data."""


def _normalize_names(names: Iterable[str]) -> List[str]:
    cleaned = []
    for name in names:
        if name is None:
            continue
        normalized = name.strip()
        if normalized:
            cleaned.append(normalized)
    return cleaned


def get_rxcui_for_name(name: str) -> str:
    response = SESSION.get(RXNORM_FIND, params={"name": name, "search": 1}, timeout=TIMEOUT)
    response.raise_for_status()
    ids = (response.json().get("idGroup") or {}).get("rxnormId") or []
    if not ids:
        raise DrugInfoError(f"No RxCUI found for {name!r}")
    return ids[0]


def get_article_by_rxcui(rxcui: str) -> tuple[str, str]:
    params = {
        "mainSearchCriteria.v.cs": "2.16.840.1.113883.6.88",
        "mainSearchCriteria.v.c": rxcui,
        "informationRecipient.languageCode.c": "en",
        "knowledgeResponseType": "application/json",
    }
    response = SESSION.get(MPL_SERVICE, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    feed = response.json().get("feed") or {}
    entries = feed.get("entry") or []
    if not entries:
        raise DrugInfoError(f"No MedlinePlus entries for RxCUI={rxcui}")
    entry = choose_best_entry(entries)
    url = strip_query(entry["link"][0]["href"])
    summary_html = (entry.get("summary") or {}).get("_value", "")
    summary_text = html.unescape(re.sub(r"<[^>]+>", " ", summary_html))
    return url, summary_text


def analyze_drugs(drug_names: Sequence[str]) -> List[dict]:
    cleaned = _normalize_names(drug_names)
    if not cleaned:
        raise ValueError("At least one drug name is required")

    articles = []
    token_lists = []

    for name in cleaned:
        rxcui = get_rxcui_for_name(name)
        url, summary = get_article_by_rxcui(rxcui)
        tokens = tokenize(summary)
        articles.append({"name": name, "url": url, "summary": summary})
        token_lists.append(tokens)

    top_tokens_per_doc = tfidf_top_terms(token_lists, top_n=5)

    results = []
    for article, tokens in zip(articles, top_tokens_per_doc):
        narrative_tokens = _filter_keywords(article["name"], tokens)
        summary_tokens = narrative_tokens or tokens
        description = None
        try:
            description = generate_drug_summary(
                drug_name=article["name"],
                article_url=article["url"],
                top_tokens=summary_tokens,
                summary_text=article["summary"],
            )
        except GenAIUnavailableError as exc:
            logger.info("GenAI unavailable: %s", exc)
            description = _fallback_description(article["name"], article["summary"], narrative_tokens)

        if not description:
            description = _fallback_description(article["name"], article["summary"], narrative_tokens)

        results.append({
            "name": article["name"],
            "url": article["url"],
            "top_tokens": tokens,
            "description": description,
        })
    return results
