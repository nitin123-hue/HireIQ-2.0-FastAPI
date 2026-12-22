# HireIQ 2.0 API interview guide

URL base: http://127.0.0.1:8000
Interactive OpenAPI documentation: /docs. Authenticated calls require
Authorization: Bearer <access_token>. Use a test account for local demos.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /health | Process liveness |
| POST | /v1/auth/register | Create account |
| POST | /v1/auth/login | Issue expiring opaque token |
| POST | /v1/auth/logout | Revoke bearer token |
| GET | /v1/config | Sample count, scorer config and LLM availability |
| POST | /v1/parse-resume | Single document, multipart |
| POST | /v1/upload-resumes | Multiple files/bulk CSV/ZIP, multipart |
| POST | /v1/extract-skills | Text to extracted skills |
| POST | /v1/analyze | Single resume and JD |
| POST | /v1/rank-candidates | Rank custom array or sample corpus |
| GET | /v1/evaluation | Saved original evaluation report |
| POST | /v1/history | Save a summary |
| GET | /v1/history | List own history |
| PUT | /v1/history/{id} | Replace full mutable summary and label |
| PATCH | /v1/history/{id} | Rename only |
| DELETE | /v1/history/{id} | Delete own summary |
| POST | /v1/feedback | Optional external skill-gap feedback |

## What to say in an interview
- REST is an architectural style; FastAPI is the Python framework used for the HTTP interface.
- Streamlit calls endpoints via requests; FastAPI validates data, authenticates the user and
  calls the existing NLP engine. The JSON response is then visualized.
- GET is a read operation. POST submits input to compute or create resources. PUT replaces
  mutable state, PATCH changes one field, DELETE removes it. Repeating successful PUT or DELETE
  has the same intended effect (idempotency), even if the DELETE response status changes.
- 200 success, 201 created, 204 successful empty response, 401 missing/invalid credentials,
  404 unknown/unowned resource, 409 duplicate account, 413 too-large upload, 422 validation
  failure, 429 rate limit, 500 unexpected backend error, 502/504 upstream provider issue.
- POST rank is computation, not guaranteed idempotent as a general HTTP method.
- Tokens are opaque random bearer credentials, not JWTs. Only token hashes are saved.
- SQLite is server-side storage. Each history query checks user ownership.
- The default inference uses pretrained Word2Vec artifacts, custom TF-IDF and calibrated
  ranking. API integration does not alter model metrics.
- The local LLM adapter is optional, and no secrets are hardcoded. Skills only are sent
  when explicitly requested; feedback is not used for hiring decisions.

## Example Python client
    import requests
    base = "http://127.0.0.1:8000"
    credentials = {"username": "your_username", "password": "your_password"}
    login = requests.post(base + "/v1/auth/login", json=credentials, timeout=10)
    login.raise_for_status()
    headers = {"Authorization": "Bearer " + login.json()["access_token"]}
    response = requests.post(
        base + "/v1/analyze",
        json={"resume": "Python SQL developer", "job_description": "Python SQL Docker"},
        headers=headers, timeout=180
    )
    response.raise_for_status()
    print(response.json())

This example assumes you have already registered a test account.
