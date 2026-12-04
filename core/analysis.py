"""Structured issue analysis: categorization, severity, duplicate detection.

Deterministic parts (heuristics, text similarity) need no LLM and are fully
testable. LLM categorization is injectable via ``model_call`` and falls back
to heuristics on any failure, so callers never crash on a bad model reply.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Callable

CATEGORIES = ("bug", "feature", "question", "documentation", "performance", "other")
SEVERITIES = ("low", "medium", "high", "critical")

_LABEL_MAP = {
    "bug": "bug", "error": "bug", "defect": "bug", "regression": "bug",
    "enhancement": "feature", "feature": "feature", "feature request": "feature",
    "question": "question", "help": "question", "help wanted": "question",
    "documentation": "documentation", "docs": "documentation",
    "performance": "performance", "perf": "performance",
}

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "bug": ("error", "crash", "exception", "traceback", "fails", "failing",
            "broken", "bug", "regression", "incorrect", "not working"),
    "feature": ("feature request", "add support", "would be nice", "proposal",
                "enhancement", "allow users", "enable"),
    "question": ("how to", "how do", "question", "is it possible", "help with"),
    "documentation": ("documentation", "readme", "docs", "typo", "example in"),
    "performance": ("slow", "performance", "latency", "memory usage", "cpu", "speed up"),
}

_CRITICAL_WORDS = ("data loss", "security", "vulnerability", "crash on startup", "cannot start")
_HIGH_WORDS = ("crash", "exception", "traceback", "fails", "error", "broken")

_STOPWORDS = frozenset(
    "a an the is are was were be been to of in on for with when i it this that and or not no".split()
)


def _text(issue: dict) -> str:
    return f"{issue.get('title', '')} {issue.get('body', '') or ''}".lower()


def normalize_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS}


def heuristic_categorize(issue: dict) -> dict:
    """Label/keyword classification. Always returns a valid result."""
    labels = [str(l).lower() for l in issue.get("labels", [])]
    text = _text(issue)
    category, confidence = "other", 0.3
    for label in labels:
        if label in _LABEL_MAP:
            category, confidence = _LABEL_MAP[label], 0.9
            break
    if category == "other":
        for cat, words in _KEYWORDS.items():
            if any(w in text for w in words):
                category, confidence = cat, 0.65
                break
    if category == "bug":
        if any(w in text for w in _CRITICAL_WORDS):
            severity = "critical"
        elif any(w in text for w in _HIGH_WORDS):
            severity = "high"
        else:
            severity = "medium"
    else:
        severity = "low"
    return {"category": category, "severity": severity, "confidence": confidence,
            "rationale": "heuristic (labels/keywords)"}


def similarity(a: dict, b: dict) -> float:
    """0..1 text similarity between two issues (title-weighted)."""
    ta, tb = normalize_tokens(_text(a)), normalize_tokens(_text(b))
    if not ta or not tb:
        return 0.0
    jaccard = len(ta & tb) / len(ta | tb)
    title_ratio = SequenceMatcher(
        None, str(a.get("title", "")).lower(), str(b.get("title", "")).lower()
    ).ratio()
    return round(0.6 * jaccard + 0.4 * title_ratio, 3)


def find_duplicates(issues: list[dict], threshold: float = 0.6) -> list[dict]:
    """Candidate duplicate pairs at/above threshold, most similar first."""
    pairs = []
    for i in range(len(issues)):
        for j in range(i + 1, len(issues)):
            score = similarity(issues[i], issues[j])
            if score >= threshold:
                pairs.append({
                    "numbers": [issues[i]["number"], issues[j]["number"]],
                    "titles": [issues[i].get("title", ""), issues[j].get("title", "")],
                    "similarity": score,
                    "reason": "high title/body text similarity (lexical match only)",
                })
    return sorted(pairs, key=lambda p: p["similarity"], reverse=True)


def build_categorization_prompt(issues: list[dict]) -> str:
    payload = [{
        "number": i["number"], "title": i.get("title", ""),
        "labels": i.get("labels", []), "body": (i.get("body") or "")[:400],
    } for i in issues]
    return (
        "Classify each GitHub issue. Reply with ONLY a JSON array, one object per issue: "
        '{"number": int, "category": one of '
        f"{list(CATEGORIES)}, \"severity\": one of {list(SEVERITIES)}, "
        '"confidence": 0.0-1.0, "rationale": "one short sentence"}.\n'
        f"Issues:\n{json.dumps(payload, indent=2)}"
    )


def parse_categorization(raw: str, issues: list[dict]) -> list[dict]:
    """Validate an LLM JSON reply; per-issue heuristic fallback where invalid."""
    by_number: dict[int, dict] = {}
    if raw:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
        start, end = text.find("["), text.rfind("]")
        if 0 <= start < end:
            try:
                for item in json.loads(text[start:end + 1]):
                    if isinstance(item, dict) and "number" in item:
                        by_number[int(item["number"])] = item
            except (ValueError, TypeError):
                by_number = {}
    results = []
    for issue in issues:
        fallback = heuristic_categorize(issue)
        item = by_number.get(issue["number"])
        if item is None:
            chosen = fallback
        else:
            category = item.get("category") if item.get("category") in CATEGORIES else fallback["category"]
            severity = item.get("severity") if item.get("severity") in SEVERITIES else fallback["severity"]
            try:
                confidence = min(1.0, max(0.0, float(item.get("confidence", fallback["confidence"]))))
            except (TypeError, ValueError):
                confidence = fallback["confidence"]
            chosen = {"category": category, "severity": severity, "confidence": confidence,
                      "rationale": str(item.get("rationale") or fallback["rationale"])[:300]}
        results.append({
            "number": issue["number"], "title": issue.get("title", ""),
            "labels": issue.get("labels", []), "url": issue.get("url"),
            **chosen,
        })
    return results


def _default_model_call(prompt: str) -> str:
    from langchain_groq import ChatGroq

    from core.config import (
        GROQ_API_KEY,
        LANGSMITH_PROJECT,
        LANGSMITH_TRACING_ENABLED,
        MAX_CATEGORIZATION_TOKENS,
        MODEL_FALLBACK,
        MODEL_PRIMARY,
    )

    primary = ChatGroq(model=MODEL_PRIMARY, api_key=GROQ_API_KEY, temperature=0,
                       max_tokens=MAX_CATEGORIZATION_TOKENS)
    fallback = ChatGroq(model=MODEL_FALLBACK, api_key=GROQ_API_KEY, temperature=0,
                        max_tokens=MAX_CATEGORIZATION_TOKENS)
    resp = primary.with_fallbacks([fallback]).invoke(
        prompt,
        config={
            "run_name": "issue-categorization",
            "metadata": {
                "component": "issue_analysis",
                "langsmith_project": LANGSMITH_PROJECT,
                "langsmith_tracing_enabled": LANGSMITH_TRACING_ENABLED,
            },
            "tags": ["repo-intel-agent", "issue-analysis"],
        },
    )
    content = resp.content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def categorize_issues(
    issues: list[dict], model_call: Callable[[str], str] | None = None
) -> list[dict]:
    """LLM classification with full heuristic fallback. Never raises."""
    if not issues:
        return []
    raw = ""
    try:
        raw = (model_call or _default_model_call)(build_categorization_prompt(issues))
    except Exception:
        raw = ""
    return parse_categorization(raw, issues)


def analyze_issues(
    issues: list[dict],
    model_call: Callable[[str], str] | None = None,
    duplicate_threshold: float = 0.6,
) -> dict[str, Any]:
    categorized = categorize_issues(issues, model_call=model_call)
    counts: dict[str, int] = {}
    for item in categorized:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    return {
        "count": len(categorized),
        "category_counts": counts,
        "issues": categorized,
        "duplicate_candidates": find_duplicates(issues, threshold=duplicate_threshold),
    }
