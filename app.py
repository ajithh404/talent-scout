import logging
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agents.jd_parser import parse_jd
from agents.matcher import load_candidates, score_candidates
from agents.outreach import run_outreach
from agents.ranker import rank_candidates, to_csv_rows
from utils.groq_client import GroqClient, has_api_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
LOGGER = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
CANDIDATES_PATH = BASE_DIR / "data" / "candidates.json"

SAMPLE_JD = """Senior Generative AI Engineer

We are hiring a Senior Generative AI Engineer to build production-grade AI assistants for enterprise workflows.
Responsibilities include designing RAG pipelines, building FastAPI services, evaluating LLM outputs, and deploying reliable ML systems.

Required skills:
- Python
- FastAPI
- LLMs
- RAG
- Vector Databases
- AWS

Nice to have:
- MLOps
- Kubernetes
- Prompt evaluation

Minimum experience: 5+ years
"""


def main() -> None:
    st.set_page_config(page_title="AI Talent Scout", page_icon="TS", layout="wide")
    inject_styles()

    st.title("AI-Powered Talent Scouting & Engagement Agent")
    st.caption("Paste a job description, scout candidates, simulate outreach, and rank the shortlist.")

    initialize_session_state()
    render_input_page()

    if st.session_state.get("ranked_results"):
        render_results_page()


def initialize_session_state() -> None:
    defaults = {
        "parsed_jd": None,
        "scanned_count": 0,
        "shortlisted_count": 0,
        "ranked_results": [],
        "last_error": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_input_page() -> None:
    with st.container():
        st.subheader("Input")
        jd_text = st.text_area(
            "Job Description",
            height=300,
            value=st.session_state.get("jd_text", ""),
        )
        col_a, col_b = st.columns([1, 5])
        with col_a:
            analyse = st.button("Analyse & Scout", type="primary", use_container_width=True)
        with col_b:
            if st.button("Use Sample JD"):
                st.session_state["jd_text"] = SAMPLE_JD
                st.rerun()

    if analyse:
        st.session_state["jd_text"] = jd_text
        run_pipeline(jd_text)


def run_pipeline(jd_text: str) -> None:
    if not jd_text or not jd_text.strip():
        st.error("Please paste a job description before scouting candidates.")
        return

    if not has_api_key():
        st.error("GROQ_API_KEY is missing. Create a `.env` file from `.env.example` and add your Groq API key.")
        st.code("GROQ_API_KEY=your_key_here", language="bash")
        return

    progress = st.progress(0)
    status = st.empty()
    client = GroqClient()

    try:
        status.info("Parsing JD...")
        parsed_jd = parse_jd(jd_text, client)
        progress.progress(20)
        if parsed_jd.get("source") == "heuristic_fallback":
            st.warning("Groq parsing was unavailable or malformed, so the app used a local fallback parser.")

        status.info("Discovering candidates...")
        candidates = load_candidates(CANDIDATES_PATH)
        st.session_state["scanned_count"] = len(candidates)
        shortlisted = score_candidates(parsed_jd, candidates)
        st.session_state["shortlisted_count"] = len(shortlisted)
        progress.progress(45)

        if not shortlisted:
            st.session_state["parsed_jd"] = parsed_jd
            st.session_state["ranked_results"] = []
            status.warning("No candidates cleared the match threshold.")
            progress.progress(100)
            st.info("No candidates scored above 30 for this JD. Try broadening required skills or experience constraints.")
            return

        status.info("Running outreach simulations...")
        outreach_total = min(10, len(shortlisted))

        def outreach_progress(index: int, total: int, name: str) -> None:
            total = max(total, 1)
            progress.progress(min(75, 45 + int(((index - 1) / total) * 30)))
            status.info(f"Running outreach simulations... {index}/{total}: {name}")

        outreach_results = run_outreach(parsed_jd, shortlisted, client, progress_callback=outreach_progress)
        if not client.available:
            st.warning("Groq outreach was unavailable or failed, so the app used local profile-based outreach fallback to finish the run.")
        if len(outreach_results) < outreach_total:
            st.warning("Some outreach simulations could not complete. Completed candidates were ranked with safe defaults.")
        progress.progress(80)

        status.info("Ranking shortlist...")
        ranked = rank_candidates(outreach_results)
        progress.progress(100)
        status.success("Shortlist ready.")

        st.session_state["parsed_jd"] = parsed_jd
        st.session_state["ranked_results"] = ranked
        st.session_state["last_error"] = ""
    except Exception as exc:
        LOGGER.exception("Pipeline failed: %s", exc)
        st.session_state["last_error"] = str(exc)
        st.error("The scouting run could not complete. If Groq is temporarily unavailable, wait a minute and retry.")


def render_results_page() -> None:
    ranked = st.session_state.get("ranked_results", [])
    parsed_jd = st.session_state.get("parsed_jd", {}) or {}
    if not ranked:
        return

    st.divider()
    st.subheader("Results")
    render_summary(parsed_jd, ranked)
    render_ranked_table(ranked)
    render_candidate_expandables(ranked)
    render_download(ranked)


def render_summary(parsed_jd: dict[str, Any], ranked: list[dict[str, Any]]) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Role Parsed", parsed_jd.get("role_title", "Unknown Role"))
    col2.metric("Candidates Scanned", st.session_state.get("scanned_count", 0))
    col3.metric("Shortlisted", st.session_state.get("shortlisted_count", len(ranked)))
    col4.metric("Top Recommendation", ranked[0].get("recommendation", "N/A") if ranked else "N/A")

    with st.expander("Parsed JD"):
        st.json(parsed_jd)


def render_ranked_table(ranked: list[dict[str, Any]]) -> None:
    table_rows = []
    try:
        for candidate in ranked:
            table_rows.append(
                {
                    "Rank": candidate.get("rank"),
                    "Name": candidate.get("name"),
                    "Title": candidate.get("title"),
                    "Combined": candidate.get("combined_score"),
                    "Match": candidate.get("match_score"),
                    "Interest": candidate.get("interest_score"),
                    "Recommendation": candidate.get("recommendation"),
                }
            )
        df = pd.DataFrame(table_rows)
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Rank": st.column_config.NumberColumn("Rank", format="%d"),
                "Combined": st.column_config.ProgressColumn(
                    "Combined",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                ),
                "Match": st.column_config.ProgressColumn(
                    "Match",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                ),
                "Interest": st.column_config.ProgressColumn(
                    "Interest",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                ),
            },
        )
    except Exception as exc:
        LOGGER.exception("Failed to render ranked table: %s", exc)
        st.warning("Ranked table display hit a UI compatibility issue, so a compact fallback table is shown.")
        if table_rows:
            st.table(pd.DataFrame(table_rows))


def render_candidate_expandables(ranked: list[dict[str, Any]]) -> None:
    for candidate in ranked:
        explainability = candidate.get("match_explainability", {}) or {}
        label = (
            f"#{candidate.get('rank')} {candidate.get('name')} - {candidate.get('title')} "
            f"({candidate.get('combined_score')} combined)"
        )
        with st.expander(label):
            cols = st.columns(4)
            cols[0].markdown(score_badge("Combined", candidate.get("combined_score", 0)), unsafe_allow_html=True)
            cols[1].markdown(score_badge("Match", candidate.get("match_score", 0)), unsafe_allow_html=True)
            cols[2].markdown(score_badge("Interest", candidate.get("interest_score", 0)), unsafe_allow_html=True)
            cols[3].markdown(f"**Recommendation**  \n{candidate.get('recommendation', 'N/A')}")

            st.markdown("**Explainability**")
            st.write(f"Matched skills: {', '.join(explainability.get('matched_skills', []) or ['None'])}")
            st.write(f"Missing skills: {', '.join(explainability.get('missing_skills', []) or ['None'])}")
            st.write(f"Experience gap: {explainability.get('experience_gap', 'Unknown')}")
            st.write(
                f"Semantic score: {explainability.get('semantic_score', 0)} | "
                f"Keyword score: {explainability.get('keyword_score', 0)}"
            )

            st.markdown("**Interest Assessment**")
            st.write(candidate.get("interest_reasoning", "No reasoning available."))
            if candidate.get("interest_status") == "inconclusive":
                st.warning("Interest was marked inconclusive and assigned a neutral score of 50.")

            st.markdown("**Conversation Transcript**")
            for turn in candidate.get("conversation", []) or []:
                st.chat_message(turn.get("speaker", "Recruiter").lower()).write(turn.get("message", ""))


def render_download(ranked: list[dict[str, Any]]) -> None:
    try:
        csv_df = pd.DataFrame(to_csv_rows(ranked))
        csv_data = csv_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Full Results CSV",
            data=csv_data,
            file_name="talent_scout_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception as exc:
        LOGGER.exception("Failed to prepare CSV download: %s", exc)
        st.error("Could not prepare the CSV download.")


def score_style(value: Any) -> str:
    try:
        numeric = float(value)
        if numeric > 75:
            return "background-color: #d1fae5; color: #065f46; font-weight: 700;"
        if numeric >= 60:
            return "background-color: #dbeafe; color: #1e3a8a; font-weight: 700;"
        if numeric >= 45:
            return "background-color: #fef3c7; color: #92400e; font-weight: 700;"
        return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
    except Exception as exc:
        LOGGER.exception("Failed to style score value %r: %s", value, exc)
        return ""


def score_badge(label: str, value: Any) -> str:
    try:
        numeric = float(value)
        if numeric > 75:
            class_name = "score-strong"
        elif numeric >= 60:
            class_name = "score-interview"
        elif numeric >= 45:
            class_name = "score-maybe"
        else:
            class_name = "score-pass"
        return f'<span class="score-badge {class_name}">{label}: {numeric:.1f}</span>'
    except Exception as exc:
        LOGGER.exception("Failed to render score badge: %s", exc)
        return f'<span class="score-badge score-pass">{label}: N/A</span>'


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .score-badge {
            display: inline-block;
            padding: 0.35rem 0.55rem;
            border-radius: 0.4rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .score-strong { background: #d1fae5; color: #065f46; }
        .score-interview { background: #dbeafe; color: #1e3a8a; }
        .score-maybe { background: #fef3c7; color: #92400e; }
        .score-pass { background: #fee2e2; color: #991b1b; }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

