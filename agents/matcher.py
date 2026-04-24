import json
import logging
import re
from pathlib import Path
from typing import Any

from utils.embeddings import semantic_similarity

LOGGER = logging.getLogger(__name__)

SYNONYMS = {
    "ai": "artificial intelligence",
    "artificial intelligence": "artificial intelligence",
    "ml": "machine learning",
    "machine learning": "machine learning",
    "genai": "generative ai",
    "generative ai": "generative ai",
    "llm": "llms",
    "large language models": "llms",
    "large language model": "llms",
    "rag": "retrieval augmented generation",
    "retrieval-augmented generation": "retrieval augmented generation",
    "js": "javascript",
    "ts": "typescript",
    "node": "node.js",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "ms azure": "azure",
    "nlp": "natural language processing",
}


def load_candidates(path: str | Path) -> list[dict[str, Any]]:
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            candidates = json.load(file)
        if not isinstance(candidates, list):
            LOGGER.error("Candidate store is not a list.")
            return []
        return [candidate for candidate in candidates if isinstance(candidate, dict)]
    except Exception as exc:
        LOGGER.exception("Failed to load candidates from %s: %s", path, exc)
        return []


def score_candidates(
    parsed_jd: dict[str, Any],
    candidates: list[dict[str, Any]],
    threshold: float = 30.0,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    try:
        jd_summary = build_jd_summary(parsed_jd)
        required_skills = parsed_jd.get("required_skills", [])
        normalized_required = normalize_skill_set(required_skills)

        for candidate in candidates:
            result = score_candidate(candidate, parsed_jd, jd_summary, normalized_required)
            if result["match_score"] >= threshold:
                scored.append(result)
        return sorted(scored, key=lambda item: item["match_score"], reverse=True)
    except Exception as exc:
        LOGGER.exception("Candidate scoring failed: %s", exc)
        return []


def score_candidate(
    candidate: dict[str, Any],
    parsed_jd: dict[str, Any],
    jd_summary: str,
    normalized_required: set[str],
) -> dict[str, Any]:
    try:
        candidate_skills = candidate.get("skills", [])
        normalized_candidate = normalize_skill_set(candidate_skills)

        if normalized_required and normalized_candidate:
            intersection = normalized_required.intersection(normalized_candidate)
            union = normalized_required.union(normalized_candidate)
            keyword_score = round((len(intersection) / len(union)) * 100, 2)
        elif normalized_required:
            intersection = set()
            keyword_score = 0.0
        else:
            intersection = set()
            keyword_score = 50.0

        candidate_text = build_candidate_summary(candidate)
        semantic_score = semantic_similarity(jd_summary, candidate_text)
        if not normalized_candidate:
            match_score = semantic_score
        else:
            match_score = (0.4 * keyword_score) + (0.6 * semantic_score)

        required_original = [str(skill) for skill in parsed_jd.get("required_skills", [])]
        matched_skills = [
            skill
            for skill in required_original
            if normalize_skill(skill) in intersection or normalize_skill(skill) in normalized_candidate
        ]
        missing_skills = [skill for skill in required_original if skill not in matched_skills]
        experience_gap = calculate_experience_gap(parsed_jd, candidate)

        enriched = dict(candidate)
        enriched["match_score"] = round(max(0.0, min(100.0, match_score)), 2)
        enriched["match_explainability"] = {
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "experience_gap": experience_gap,
            "semantic_score": round(semantic_score, 2),
            "keyword_score": round(keyword_score, 2),
        }
        return enriched
    except Exception as exc:
        LOGGER.exception("Failed to score candidate %s: %s", candidate.get("name", "unknown"), exc)
        enriched = dict(candidate)
        enriched["match_score"] = 0.0
        enriched["match_explainability"] = {
            "matched_skills": [],
            "missing_skills": parsed_jd.get("required_skills", []),
            "experience_gap": "Unable to calculate",
            "semantic_score": 0.0,
            "keyword_score": 0.0,
        }
        return enriched


def build_jd_summary(parsed_jd: dict[str, Any]) -> str:
    try:
        parts = [
            parsed_jd.get("role_title", ""),
            parsed_jd.get("domain", ""),
            parsed_jd.get("seniority_level", ""),
            "Required skills: " + ", ".join(parsed_jd.get("required_skills", [])),
            "Nice to have: " + ", ".join(parsed_jd.get("nice_to_have_skills", [])),
            "Responsibilities: " + "; ".join(parsed_jd.get("key_responsibilities", [])),
        ]
        return " ".join(part for part in parts if part and part.strip())
    except Exception as exc:
        LOGGER.exception("Failed to build JD summary: %s", exc)
        return ""


def build_candidate_summary(candidate: dict[str, Any]) -> str:
    try:
        bio = str(candidate.get("bio", "") or "").strip()
        skills = candidate.get("skills", []) or []
        fallback = f"{candidate.get('title', '')}. Skills: {', '.join(skills)}"
        details = [
            candidate.get("title", ""),
            f"{candidate.get('years_of_experience', 0)} years of experience",
            bio if bio else fallback,
            "Skills: " + ", ".join(skills),
            "Past companies: " + ", ".join(candidate.get("past_companies", []) or []),
        ]
        return " ".join(str(part) for part in details if part)
    except Exception as exc:
        LOGGER.exception("Failed to build candidate summary for %s: %s", candidate.get("name", "unknown"), exc)
        return str(candidate.get("title", ""))


def normalize_skill_set(skills: list[Any]) -> set[str]:
    normalized: set[str] = set()
    try:
        for skill in skills or []:
            clean = normalize_skill(str(skill))
            if clean:
                normalized.add(clean)
        return normalized
    except Exception as exc:
        LOGGER.exception("Failed to normalize skills: %s", exc)
        return normalized


def normalize_skill(skill: str) -> str:
    try:
        clean = skill.lower().strip()
        clean = clean.replace("&", " and ")
        clean = re.sub(r"[^a-z0-9+#./ -]+", " ", clean)
        clean = re.sub(r"\s+", " ", clean).strip()
        clean = SYNONYMS.get(clean, clean)
        if clean.endswith("s") and clean[:-1] in SYNONYMS:
            clean = SYNONYMS[clean[:-1]]
        elif clean.endswith("s") and len(clean) > 4 and clean not in {"aws", "gcp", "css", "llms"}:
            clean = clean[:-1]
        return clean
    except Exception as exc:
        LOGGER.exception("Failed to normalize skill %r: %s", skill, exc)
        return ""


def calculate_experience_gap(parsed_jd: dict[str, Any], candidate: dict[str, Any]) -> str:
    try:
        required = int(parsed_jd.get("min_experience_years", 0) or 0)
        actual = int(candidate.get("years_of_experience", 0) or 0)
        if actual >= required:
            return f"Meets requirement ({actual} years vs {required} required)"
        return f"Gap of {required - actual} years ({actual} years vs {required} required)"
    except Exception as exc:
        LOGGER.exception("Failed to calculate experience gap: %s", exc)
        return "Unable to calculate"
