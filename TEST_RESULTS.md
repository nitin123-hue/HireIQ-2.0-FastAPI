# Upgrade verification

- Python 3.12 environment.
- Latest final automated test run: 29 passed (original tests plus API integration tests).
- API tests: real model inference for custom resumes, document parsing, skill extraction,
  validation, session authorization, history isolation, PUT/PATCH/DELETE, rate limiting.
- Live HTTP and Streamlit AppTest smoke: register, login, config, evaluation, extract skills,
  rank all 450 sample resumes, render default shortlist, and save history succeeded.
- The Streamlit original chart code emits non-blocking deprecation notices for
  use_container_width; not a runtime error.
- No model training or metric reevaluation was performed for this upgrade.
- Windows batch and Docker/Compose files were provided but not executed in this Linux environment.
- Live third-party LLM calls were not tested: no provider key was supplied. Unconfigured
  behavior was tested (503). No public hosting was performed.
