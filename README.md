# AI-Powered Talent Scouting & Engagement Agent

This Streamlit app takes a pasted job description, parses it with Groq, matches it against 30 synthetic candidates, simulates recruiter outreach, assesses candidate interest, and produces a ranked shortlist with explanations and CSV export.

## Architecture

```mermaid
flowchart TD
    A[Streamlit JD Input] --> B[JD Parser Agent]
    B --> C[Candidate Discovery and Matching]
    D[candidates.json] --> C
    C --> E[Top 10 Shortlist]
    E --> F[Conversational Outreach Agent]
    F --> G[Interest Assessment]
    G --> H[Ranking Engine]
    H --> I[Streamlit Results and CSV Export]
    J[Groq llama-3.3-70b-versatile] --> B
    J --> F
    J --> G
    K[Local all-MiniLM-L6-v2 Embeddings] --> C
```

## Setup

1. Create and activate a Python 3.11+ environment.

```bash
cd talent_scout
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Configure Groq.

```bash
copy .env.example .env
```

Edit `.env`:

```bash
GROQ_API_KEY=your_real_groq_key
```

4. Run the app.

```bash
streamlit run app.py
```

## Sample JD

```text
Senior Generative AI Engineer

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
```

## Scoring Logic

Match Score is 0-100 and combines two real signals:

- Keyword Match Score, 40% weight: Jaccard overlap between JD required skills and candidate skills, case-insensitive, with normalization for simple plurals and synonyms such as `ML` to `machine learning`.
- Semantic Similarity Score, 60% weight: cosine similarity between a JD summary and candidate profile text using local `sentence-transformers/all-MiniLM-L6-v2` embeddings.

Candidates below 30 Match Score are filtered before outreach.

Interest Score is 0-100. For the top 10 candidates by Match Score, the app simulates a 4-turn recruiter conversation. A hidden random interest level influences candidate replies but is never shown in the UI. A final Groq call reads the transcript and returns an interest score with reasoning. If replies are too short, off-topic, or the LLM call fails, the app marks the result inconclusive and assigns a neutral Interest Score of 50.

Combined Score:

```text
Combined = 0.6 * Match Score + 0.4 * Interest Score
```

Recommendation tags:

- `Strong Hire`: greater than 75
- `Interview`: 60 to 75
- `Maybe`: 45 to 59
- `Pass`: below 45

## APIs and Tools

- Groq API: chat completions with `llama-3.3-70b-versatile`, the official replacement for the decommissioned `llama3-70b-8192`. Groq free-tier limits can change; at the time this app was designed, free usage commonly had low request-per-minute limits, so the outreach agent waits 2 seconds between simulation calls and retries rate limits with exponential backoff.
- sentence-transformers: local embeddings with `all-MiniLM-L6-v2`, no embedding API cost.
- PyTorch CPU wheel: pinned through the official CPU wheel index.
- Streamlit: local or Streamlit Cloud UI.
- pandas and scikit-learn: table export and cosine similarity support.

## Project Structure

```text
talent_scout/
├── app.py
├── agents/
│   ├── __init__.py
│   ├── jd_parser.py
│   ├── matcher.py
│   ├── outreach.py
│   └── ranker.py
├── data/
│   └── candidates.json
├── utils/
│   ├── __init__.py
│   ├── groq_client.py
│   └── embeddings.py
├── requirements.txt
├── .env.example
└── README.md
```

## Known Limitations

- Candidate conversations are simulated, not real outreach. They are useful for demos and ranking logic, but not a substitute for actual candidate engagement.
- The synonym map is intentionally small and transparent. It improves common skill matching but will not cover every technology alias.
- Groq rate limits may slow full outreach runs. The app uses capped retries and neutral fallback scoring when calls cannot complete.
- The first embedding run downloads and loads `all-MiniLM-L6-v2`, which can take time on a fresh machine.
- No database is used. Results live in Streamlit session state and downloads only.

