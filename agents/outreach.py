import json
import logging
import random
import time
from typing import Any, Callable

from utils.groq_client import GroqClient, extract_json_object

LOGGER = logging.getLogger(__name__)

INTEREST_LEVELS = ["high", "medium", "low"]
INTEREST_BASE_SCORES = {"high": 84, "medium": 66, "low": 42}


def run_outreach(
    parsed_jd: dict[str, Any],
    candidates: list[dict[str, Any]],
    groq_client: GroqClient | None = None,
    max_candidates: int = 10,
    sleep_seconds: float = 2.0,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    client = groq_client or GroqClient()
    results: list[dict[str, Any]] = []
    selected = candidates[:max_candidates]
    try:
        total = len(selected)
        for index, candidate in enumerate(selected, start=1):
            name = str(candidate.get("name", "candidate"))
            if progress_callback:
                progress_callback(index, total, name)
            enriched = simulate_candidate_outreach(parsed_jd, candidate, client, sleep_seconds)
            results.append(enriched)
        return results
    except Exception as exc:
        LOGGER.exception("Outreach workflow failed: %s", exc)
        return results


def simulate_candidate_outreach(
    parsed_jd: dict[str, Any],
    candidate: dict[str, Any],
    client: GroqClient,
    sleep_seconds: float = 2.0,
) -> dict[str, Any]:
    enriched = dict(candidate)
    hidden_interest = assign_hidden_interest(candidate)
    try:
        recruiter_intro = build_intro_message(parsed_jd, candidate)

        if client.available:
            time.sleep(sleep_seconds)
        candidate_first = simulate_candidate_response(
            client=client,
            parsed_jd=parsed_jd,
            candidate=candidate,
            hidden_interest=hidden_interest,
            transcript=[{"speaker": "Recruiter", "message": recruiter_intro}],
            turn_goal="Respond to the initial recruiter outreach with realistic interest, constraints, and tone.",
            response_kind="initial",
        )

        recruiter_follow_up = build_follow_up_message(parsed_jd, candidate)
        transcript = [
            {"speaker": "Recruiter", "message": recruiter_intro},
            {"speaker": "Candidate", "message": candidate_first},
            {"speaker": "Recruiter", "message": recruiter_follow_up},
        ]

        if client.available:
            time.sleep(sleep_seconds)
        candidate_final = simulate_candidate_response(
            client=client,
            parsed_jd=parsed_jd,
            candidate=candidate,
            hidden_interest=hidden_interest,
            transcript=transcript,
            turn_goal="Answer availability and the technical question in a concise, realistic way.",
            response_kind="final",
        )
        transcript.append({"speaker": "Candidate", "message": candidate_final})

        if is_inconclusive(candidate_first) or is_inconclusive(candidate_final):
            local = local_interest_assessment(candidate, transcript, hidden_interest, "Candidate response was too short or off-topic.")
            enriched.update(local)
            return enriched

        if client.available:
            time.sleep(sleep_seconds)
            assessment = assess_interest(client, parsed_jd, candidate, transcript)
        else:
            assessment = local_interest_assessment(candidate, transcript, hidden_interest)

        enriched["conversation"] = transcript
        enriched["interest_score"] = assessment["interest_score"]
        enriched["interest_reasoning"] = assessment["reasoning"]
        enriched["interest_status"] = assessment["status"]
        return enriched
    except Exception as exc:
        LOGGER.exception("Outreach simulation failed for %s: %s", candidate.get("name", "unknown"), exc)
        transcript = enriched.get("conversation", [])
        enriched.update(local_interest_assessment(candidate, transcript, hidden_interest, "Outreach simulation failed safely."))
        return enriched


def assign_hidden_interest(candidate: dict[str, Any]) -> str:
    availability = str(candidate.get("availability", "")).lower()
    if any(term in availability for term in ["actively", "available immediately", "available for calls", "exploring"]):
        weights = [0.55, 0.35, 0.10]
    elif any(term in availability for term in ["passive", "selective", "right opportunity"]):
        weights = [0.20, 0.45, 0.35]
    else:
        weights = [0.35, 0.45, 0.20]
    return random.choices(INTEREST_LEVELS, weights=weights, k=1)[0]


def build_intro_message(parsed_jd: dict[str, Any], candidate: dict[str, Any]) -> str:
    try:
        role = parsed_jd.get("role_title", "the role")
        skills = candidate.get("skills", []) or []
        named_skills = ", ".join(skills[:2]) if skills else "your background"
        return (
            f"Hi {candidate.get('name', 'there')}, I came across your profile and your work with "
            f"{named_skills} stood out. I am hiring for {role} and think your experience as "
            f"{candidate.get('title', 'a specialist')} could be a strong fit. Would you be open to a quick chat?"
        )
    except Exception as exc:
        LOGGER.exception("Failed to build intro message: %s", exc)
        return "Hi, I am hiring for a role that may fit your background. Would you be open to a quick chat?"


def build_follow_up_message(parsed_jd: dict[str, Any], candidate: dict[str, Any]) -> str:
    try:
        role = parsed_jd.get("role_title", "this role")
        required = parsed_jd.get("required_skills", []) or candidate.get("skills", []) or ["the core technical stack"]
        technical_focus = required[0]
        availability = candidate.get("availability", "your availability")
        return (
            f"Thanks for sharing that. What does your availability look like compared with "
            f"'{availability}', and how would you approach the {technical_focus} aspect of {role}?"
        )
    except Exception as exc:
        LOGGER.exception("Failed to build follow-up message: %s", exc)
        return "Thanks for sharing. What is your availability, and how would you approach the technical scope?"


def simulate_candidate_response(
    client: GroqClient,
    parsed_jd: dict[str, Any],
    candidate: dict[str, Any],
    hidden_interest: str,
    transcript: list[dict[str, str]],
    turn_goal: str,
    response_kind: str,
) -> str:
    if not client.available:
        return local_candidate_response(parsed_jd, candidate, hidden_interest, response_kind)

    try:
        prompt = f"""
You are simulating a real candidate in a recruiter outreach conversation.
Do not reveal the hidden interest level directly.

Candidate profile JSON:
{json.dumps(candidate, ensure_ascii=False)}

Hidden interest level: {hidden_interest}
Job role: {parsed_jd.get("role_title", "Unknown Role")}
Required skills: {parsed_jd.get("required_skills", [])}
Conversation so far:
{json.dumps(transcript, ensure_ascii=False)}

Turn goal: {turn_goal}

Respond as the candidate in 2-5 sentences. Mention realistic availability, motivation, concerns, or technical fit based on the profile.
""".strip()
        response = client.chat(
            [
                {"role": "system", "content": "You write realistic candidate replies for recruiting simulations."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.75,
            max_tokens=350,
        )
        if response:
            return response
        LOGGER.error("Groq returned an empty candidate simulation response. Using local fallback.")
        return local_candidate_response(parsed_jd, candidate, hidden_interest, response_kind)
    except Exception as exc:
        LOGGER.exception("Candidate simulation call failed: %s", exc)
        return local_candidate_response(parsed_jd, candidate, hidden_interest, response_kind)


def local_candidate_response(
    parsed_jd: dict[str, Any],
    candidate: dict[str, Any],
    hidden_interest: str,
    response_kind: str,
) -> str:
    name = str(candidate.get("name", "I"))
    title = str(candidate.get("title", "specialist"))
    availability = str(candidate.get("availability", "I would need to check timing"))
    skills = candidate.get("skills", []) or []
    skill_text = ", ".join(skills[:3]) if skills else "the role's core requirements"
    role = parsed_jd.get("role_title", "the role")
    required = parsed_jd.get("required_skills", []) or []
    focus = required[0] if required else (skills[0] if skills else "the technical scope")

    if response_kind == "initial":
        if hidden_interest == "high":
            return f"Thanks for reaching out. {role} sounds closely aligned with my {title} work, especially around {skill_text}. {availability}, and I would be happy to learn more about the team and scope."
        if hidden_interest == "medium":
            return f"Thanks for thinking of me. The role sounds relevant to my background in {skill_text}, though I would want to understand the roadmap and expectations first. {availability}."
        return f"Thanks for reaching out. I am not actively looking, but the connection to {skill_text} is interesting enough that I can review the details. {availability}."

    if hidden_interest == "high":
        return f"On availability, {availability.lower()}. For {focus}, I would start by clarifying success metrics, then design a practical implementation path based on my experience with {skill_text}. This sounds worth a deeper conversation."
    if hidden_interest == "medium":
        return f"My availability is: {availability}. For {focus}, I would first assess the current architecture and constraints, then propose an incremental approach. I am open to a call if the role scope is a strong fit."
    return f"Availability-wise, {availability.lower()}. I can speak at a high level about {focus}, but I would need stronger clarity on compensation, remote flexibility, and growth path before getting too far."


def assess_interest(
    client: GroqClient,
    parsed_jd: dict[str, Any],
    candidate: dict[str, Any],
    transcript: list[dict[str, str]],
) -> dict[str, Any]:
    safe_default = local_interest_assessment(candidate, transcript, "medium", "Interest is inconclusive because the assessment could not be completed reliably.")
    if not client.available:
        return safe_default
    try:
        prompt = f"""
Assess the candidate's genuine interest from the conversation.

Return JSON parsable by json.loads() using exactly this format:
{{
  "interest_score": 0,
  "reasoning": "1-2 sentences explaining the score",
  "status": "clear|inconclusive"
}}

Scoring guidance:
- 80-100: clearly enthusiastic, available, asks useful questions, and sees strong fit.
- 60-79: interested but has some timing, scope, compensation, or role concerns.
- 40-59: polite or uncertain with limited commitment.
- 0-39: not interested, unavailable, or poor fit.

Candidate: {candidate.get("name", "Unknown")}
Role: {parsed_jd.get("role_title", "Unknown Role")}
Transcript:
{json.dumps(transcript, ensure_ascii=False)}
""".strip()
        response = client.chat(
            [
                {"role": "system", "content": "You are an objective recruiting interest assessor. Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        parsed = extract_json_object(response)
        if not parsed:
            LOGGER.error("Interest assessment returned malformed JSON. Using local fallback.")
            return safe_default
        score = int(float(parsed.get("interest_score", 50)))
        reasoning = str(parsed.get("reasoning", "")).strip()
        status = str(parsed.get("status", "clear")).strip().lower()
        return {
            "interest_score": max(0, min(100, score)),
            "reasoning": reasoning or safe_default["reasoning"],
            "status": "inconclusive" if status == "inconclusive" else "clear",
        }
    except Exception as exc:
        LOGGER.exception("Interest assessment failed: %s", exc)
        return safe_default


def local_interest_assessment(
    candidate: dict[str, Any],
    transcript: list[dict[str, str]],
    hidden_interest: str,
    reason_override: str = "",
) -> dict[str, Any]:
    base = INTEREST_BASE_SCORES.get(hidden_interest, 50)
    availability = str(candidate.get("availability", "")).lower()
    if any(term in availability for term in ["available immediately", "actively", "available for calls"]):
        base += 6
    if any(term in availability for term in ["passive", "selective", "60 days"]):
        base -= 8
    score = max(0, min(100, base))
    if reason_override:
        reasoning = reason_override
        status = "inconclusive"
        score = 50 if "too short" in reason_override.lower() or "failed" in reason_override.lower() else score
    else:
        reasoning = "Interest was estimated from the simulated transcript, availability, and candidate profile because Groq outreach assessment was unavailable."
        status = "clear"
    return {
        "conversation": transcript,
        "interest_score": score,
        "reasoning": reasoning,
        "interest_reasoning": reasoning,
        "status": status,
        "interest_status": status,
    }


def is_inconclusive(response: str) -> bool:
    try:
        words = response.split()
        lowered = response.lower()
        off_topic_markers = ["i cannot", "as an ai", "language model", "cannot assist"]
        return len(words) < 8 or any(marker in lowered for marker in off_topic_markers)
    except Exception as exc:
        LOGGER.exception("Failed to evaluate response quality: %s", exc)
        return True
