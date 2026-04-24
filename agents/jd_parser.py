import logging
import re
from typing import Any

from utils.groq_client import GroqClient, extract_json_object

LOGGER = logging.getLogger(__name__)

JD_SCHEMA_KEYS = {
    "required_skills": list,
    "nice_to_have_skills": list,
    "min_experience_years": (int, float),
    "role_title": str,
    "domain": str,
    "seniority_level": str,
    "key_responsibilities": list,
}


def empty_jd_parse() -> dict[str, Any]:
    return {
        "required_skills": [],
        "nice_to_have_skills": [],
        "min_experience_years": 0,
        "role_title": "Unknown Role",
        "domain": "Unknown",
        "seniority_level": "Unknown",
        "key_responsibilities": [],
        "source": "empty_input",
        "error": "Please paste a job description before scouting candidates.",
    }


def heuristic_parse(jd_text: str, error: str = "") -> dict[str, Any]:
    """Safe fallback that extracts useful fields without an LLM."""
    try:
        lowered = jd_text.lower()
        known_skills = [
            "python",
            "fastapi",
            "django",
            "flask",
            "java",
            "spring boot",
            "javascript",
            "typescript",
            "react",
            "node.js",
            "sql",
            "postgresql",
            "aws",
            "azure",
            "gcp",
            "docker",
            "kubernetes",
            "terraform",
            "machine learning",
            "ml",
            "deep learning",
            "llms",
            "rag",
            "nlp",
            "pytorch",
            "spark",
            "kafka",
            "airflow",
            "devops",
            "ci/cd",
            "product management",
            "analytics",
        ]
        required = [skill for skill in known_skills if skill in lowered]
        exp_match = re.search(r"(\d+)\+?\s*(?:years|yrs)", lowered)
        min_exp = int(exp_match.group(1)) if exp_match else 0
        first_line = next((line.strip("-*# \t") for line in jd_text.splitlines() if line.strip()), "Unknown Role")
        role_title = first_line[:80] if len(first_line) > 3 else "Unknown Role"
        domain = _infer_domain(lowered)
        seniority = _infer_seniority(lowered, min_exp)
        responsibilities = [
            line.strip("-* \t")
            for line in jd_text.splitlines()
            if line.strip().startswith(("-", "*")) and len(line.strip()) > 10
        ][:8]
        return {
            "required_skills": sorted(set(required)),
            "nice_to_have_skills": [],
            "min_experience_years": min_exp,
            "role_title": role_title,
            "domain": domain,
            "seniority_level": seniority,
            "key_responsibilities": responsibilities,
            "source": "heuristic_fallback",
            "error": error,
        }
    except Exception as exc:
        LOGGER.exception("Heuristic JD parsing failed: %s", exc)
        fallback = empty_jd_parse()
        fallback["error"] = error or "Could not parse the JD."
        return fallback


def parse_jd(jd_text: str, groq_client: GroqClient | None = None) -> dict[str, Any]:
    if not jd_text or not jd_text.strip():
        LOGGER.error("Empty JD submitted.")
        return empty_jd_parse()

    client = groq_client or GroqClient()
    prompts = [_build_prompt(jd_text, strict=False), _build_prompt(jd_text, strict=True)]
    last_error = ""

    for index, prompt in enumerate(prompts):
        try:
            content = client.chat(
                [
                    {
                        "role": "system",
                        "content": "You are a precise recruiting analyst. Return only valid JSON objects when asked.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=900,
                response_format={"type": "json_object"},
            )
            parsed = extract_json_object(content)
            if parsed is None:
                last_error = f"Groq returned malformed JSON on attempt {index + 1}."
                continue
            validated = validate_jd_payload(parsed)
            validated["source"] = "groq"
            validated["error"] = ""
            return validated
        except Exception as exc:
            last_error = f"JD parser failed on attempt {index + 1}: {exc}"
            LOGGER.exception(last_error)

    LOGGER.error("Falling back to heuristic JD parser: %s", last_error)
    return heuristic_parse(jd_text, error=last_error or "Groq could not parse the JD.")


def validate_jd_payload(payload: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, expected_type in JD_SCHEMA_KEYS.items():
        value = payload.get(key)
        if key in {"required_skills", "nice_to_have_skills", "key_responsibilities"}:
            clean[key] = _clean_list(value)
        elif key == "min_experience_years":
            clean[key] = _clean_experience(value)
        else:
            clean[key] = str(value).strip() if isinstance(value, expected_type) and str(value).strip() else "Unknown"
    return clean


def _build_prompt(jd_text: str, strict: bool) -> str:
    strict_line = "The previous response was invalid. Return ONLY a raw JSON object with no markdown or commentary." if strict else ""
    return f"""
Extract structured recruiting requirements from this job description.
{strict_line}

Required JSON output format:
{{
  "required_skills": ["skill1", "skill2"],
  "nice_to_have_skills": ["skill3"],
  "min_experience_years": 0,
  "role_title": "string",
  "domain": "string",
  "seniority_level": "Intern|Junior|Mid|Senior|Staff|Manager|Unknown",
  "key_responsibilities": ["responsibility1", "responsibility2"]
}}

Rules:
- Include only skills that are directly supported by the JD.
- Use a number for min_experience_years. If no minimum is stated, use 0.
- Handle bullet points, paragraph blobs, and mixed formatting.
- Return valid JSON parsable by json.loads().

Job description:
{jd_text}
""".strip()


def _clean_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _clean_experience(value: Any) -> int:
    try:
        numeric = int(float(value))
        return max(0, numeric)
    except Exception as exc:
        LOGGER.exception("Invalid min_experience_years value %r: %s", value, exc)
        return 0


def _infer_domain(lowered_jd: str) -> str:
    if any(term in lowered_jd for term in ["machine learning", "ml", "llm", "rag", "ai", "nlp"]):
        return "Artificial Intelligence"
    if any(term in lowered_jd for term in ["devops", "sre", "kubernetes", "terraform", "infrastructure"]):
        return "Cloud Infrastructure"
    if any(term in lowered_jd for term in ["data", "analytics", "warehouse", "spark"]):
        return "Data"
    if any(term in lowered_jd for term in ["product manager", "roadmap", "go-to-market"]):
        return "Product Management"
    return "Software Engineering"


def _infer_seniority(lowered_jd: str, min_exp: int) -> str:
    if "staff" in lowered_jd or "principal" in lowered_jd:
        return "Staff"
    if "manager" in lowered_jd or "lead" in lowered_jd:
        return "Manager"
    if "senior" in lowered_jd or min_exp >= 5:
        return "Senior"
    if "junior" in lowered_jd or min_exp <= 2:
        return "Junior"
    return "Mid"
