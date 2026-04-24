import logging
from typing import Any

LOGGER = logging.getLogger(__name__)


def rank_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    try:
        for candidate in candidates:
            ranked.append(add_ranking_fields(candidate))
        ranked.sort(key=lambda item: item["combined_score"], reverse=True)
        for index, candidate in enumerate(ranked, start=1):
            candidate["rank"] = index
        return ranked
    except Exception as exc:
        LOGGER.exception("Failed to rank candidates: %s", exc)
        return ranked


def add_ranking_fields(candidate: dict[str, Any]) -> dict[str, Any]:
    try:
        match_score = float(candidate.get("match_score", 0) or 0)
        interest_score = float(candidate.get("interest_score", 50) or 50)
        combined = (0.6 * match_score) + (0.4 * interest_score)
        enriched = dict(candidate)
        enriched["match_score"] = round(match_score, 2)
        enriched["interest_score"] = round(interest_score, 2)
        enriched["combined_score"] = round(combined, 2)
        enriched["recommendation"] = recommendation_tag(combined)
        return enriched
    except Exception as exc:
        LOGGER.exception("Failed to add ranking fields for %s: %s", candidate.get("name", "unknown"), exc)
        enriched = dict(candidate)
        enriched["match_score"] = 0.0
        enriched["interest_score"] = 50.0
        enriched["combined_score"] = 20.0
        enriched["recommendation"] = "Pass"
        return enriched


def recommendation_tag(combined_score: float) -> str:
    try:
        if combined_score > 75:
            return "Strong Hire"
        if combined_score >= 60:
            return "Interview"
        if combined_score >= 45:
            return "Maybe"
        return "Pass"
    except Exception as exc:
        LOGGER.exception("Failed to assign recommendation tag: %s", exc)
        return "Pass"


def to_csv_rows(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        for candidate in candidates:
            explainability = candidate.get("match_explainability", {}) or {}
            transcript = candidate.get("conversation", []) or []
            rows.append(
                {
                    "Rank": candidate.get("rank", ""),
                    "Name": candidate.get("name", ""),
                    "Title": candidate.get("title", ""),
                    "Combined Score": candidate.get("combined_score", 0),
                    "Match Score": candidate.get("match_score", 0),
                    "Interest Score": candidate.get("interest_score", 0),
                    "Recommendation": candidate.get("recommendation", ""),
                    "Matched Skills": ", ".join(explainability.get("matched_skills", []) or []),
                    "Missing Skills": ", ".join(explainability.get("missing_skills", []) or []),
                    "Experience Gap": explainability.get("experience_gap", ""),
                    "Interest Reasoning": candidate.get("interest_reasoning", ""),
                    "Conversation Transcript": format_transcript(transcript),
                }
            )
        return rows
    except Exception as exc:
        LOGGER.exception("Failed to convert ranked candidates to CSV rows: %s", exc)
        return rows


def format_transcript(transcript: list[dict[str, str]]) -> str:
    try:
        return "\n".join(f"{turn.get('speaker', 'Unknown')}: {turn.get('message', '')}" for turn in transcript)
    except Exception as exc:
        LOGGER.exception("Failed to format transcript: %s", exc)
        return ""
