# HireIQ 2.0 — Start here

## Privacy-safe repository snapshot

This copy intentionally excludes the original real-resume corpus, annotated resume text and labels, trained model artifacts, evaluation outputs and dashboard screenshots. No original candidate data is included. Historical metrics in the project documentation describe the original local project, not this sanitized snapshot.

To run the sample workflow, install the dependencies, copy the fully synthetic example CSV from `data/examples/synthetic_resumes.csv` to `data/resumes/resumes.csv`, install the training dependencies, and run `python train_models.py` before launching with `python run_hireiq.py`. This small synthetic fixture is only a smoke-test input and is not the original benchmark. Original calibration, evaluation and model-dependent tests require appropriate authorized local data and rebuilt models. See DATA_SOURCES.md for provenance; do not commit real resumes, credentials or generated personal data.

Original custom NLP and ML engine + real authenticated REST API. Read README.md for the original
model methodology, reported benchmarks and ethical limitations. This upgrade does not retrain models or
claim better accuracy. It is a local educational prototype for human recruitment review only.

## Windows / VS Code (recommended)
1. Extract the entire ZIP. Open the HireIq folder in VS Code (the folder containing app.py).
2. Install Python 3.11 or 3.12 if needed. Open Terminal > New Terminal.
3. Run these commands in PowerShell (activation not required):

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe run_hireiq.py

Alternative: double-click start_windows.bat (uses the default installed Python 3).
Use Ctrl+C in the terminal to stop both services. First installation requires internet.
If port 8000 or 8501 is in use, close the other local server first.

- Dashboard: http://127.0.0.1:8501
- Swagger API documentation and testing: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Choose Create account on first use. Use a new username (at least 3 characters) and a password
of at least 10 characters. There is no default password. Sign in normally next time.
The first analysis loads the trained artifacts and prepares the 450-resume corpus, which can
take a minute or two on slower computers. Python/PyTorch training is NOT required to run the app.
Default view is the original Shortlist. Use History to review, rename and delete saved summaries.
No uploaded CV text is persisted by the new API. Summary saving is explicit.
Use the anonymous-mode view to hide identifying information; it is not a guarantee of unbiased scoring.

## Separate terminals (for learning / debugging)
After dependency installation, in terminal 1:

    .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

In terminal 2:

    .\.venv\Scripts\python.exe -m streamlit run app.py

On Linux/macOS use python3 -m venv .venv and .venv/bin/python in the commands.

## How to test your REST API in Swagger
1. Open /docs; POST /v1/auth/register with {"username":"nitin_demo","password":"a-unique-demo-password"}.
2. POST /v1/auth/login with those credentials. Copy access_token.
3. Click Authorize; paste the token (without adding the word Bearer).
4. POST /v1/analyze with:
   {"resume":"Python and SQL developer with machine learning projects",
    "job_description":"Python SQL Docker developer","must_have_skills":["python"]}
5. Inspect the real JSON output including percentage, matched_skills, missing_skills and why_this_rank.
6. Explore GET /v1/evaluation, POST /v1/extract-skills, POST /v1/rank-candidates and history (GET, POST, PUT, PATCH, DELETE).
7. Try no token (401), an invalid payload (422), duplicate registration (409), an unknown
   history item (404), and exceeding the configured per-minute limit (429).

## New components
- backend/main.py: FastAPI routes, bearer auth dependency, validation/errors, upload and rate limits.
- backend/service.py: existing NLP service, loads models on demand and caches sample features in memory.
- backend/schemas.py: Pydantic request models with input limits.
- backend/db.py: SQLite accounts, history and revocable 24-hour bearer sessions.
- backend/uploads.py: bounded PDF/DOCX/TXT/CSV/ZIP ingestion, with per-document failures.
- ui/api_client.py: requests-based HTTP client; per-browser-session cache, timeouts and error display.
- app.py: original dashboard views powered by backend results. Under the Hood still uses local
  algorithms for educational trace visualizations, not for ranking.
- run_hireiq.py: launch both services.
- tests/test_rest_api.py: real-model API integration tests.

## Authentication, persistence and rate limits
Passwords use salted PBKDF2-HMAC-SHA256 (600,000 iterations); sessions use random bearer
tokens, stored as hashes. These are opaque tokens, not JWTs. History operations are scoped to
the authenticated account. The database is created at runtime/hireiq.sqlite3 (or HIREIQ_DB).
Only counts, score and skill labels plus a role label are stored by the history API.
Use genuine consent before processing someone else's CV. Do not publish the corpus or real
resumes without checking data rights. Do not expose local HTTP ports on public networks.
Rate limiting is local, in-memory, per peer IP, per minute: 120 general requests and
10 auth requests, configurable with HIREIQ_RATE_LIMIT and HIREIQ_AUTH_RATE_LIMIT.
For production use HTTPS, a gateway/distributed limits, external identity management,
request-size controls at the proxy, DB backups, retention and privacy policy. Do not
run the local demo as a public hiring system without security and fairness review.

## Optional LLM feedback (not needed for local operation)
The /v1/feedback endpoint uses an OpenAI-compatible chat-completions API if an HTTPS
endpoint URL, a valid key and a model identifier are configured. In PowerShell:
    $env:HIREIQ_LLM_URL="https://YOUR_PROVIDER/FULL_CHAT_COMPLETIONS_PATH"
    $env:HIREIQ_LLM_KEY="YOUR_KEY"
    $env:HIREIQ_LLM_MODEL="YOUR_MODEL"
Then restart the launcher. Use real provider values, not these placeholders.
A feedback button appears in the shortlist. Only skill labels are sent when explicitly clicked,
never complete resumes. This endpoint is optional and may incur third-party charges;
it does not change scores. No provider credentials are shipped. No automatic retry of POSTs:
timeouts and provider errors are surfaced. Check your provider docs for compatible configuration.

## Docker (optional)
Install Docker Desktop and run docker compose up --build from the project folder.
Both ports are bound to localhost. SQLite persists in a named volume. To stop: docker compose down.
The Docker files are provided for local containerization; no public cloud deployment is performed.
The optional .env.example can be copied to .env for Compose settings. Never commit actual keys.

## Run automated tests
    .\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
    .\.venv\Scripts\python.exe -m pytest tests/ -v

For training only, install requirements-train.txt. The original model evaluation is separately
reproducible with python run_evaluation.py. Existing model metrics in README.md were carried over.

## Interview summary
The existing NLP pipeline is encapsulated in a service accessed by a FastAPI backend.
Streamlit is an HTTP client. Pydantic validates structured input before model execution.
SQLite stores user-scoped analysis summaries. The model is loaded lazily and sample features
are reused across requests. The HTTP layer uses appropriate status codes and timeouts.
The core model and its accuracy are independent of the API framework.
