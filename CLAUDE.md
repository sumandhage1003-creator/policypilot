# PolicyPilot — notes for Claude Code

Hybrid-RAG compliance assistant (EU AI Act, GDPR, NIST AI RMF). Python 3.11+, package in `src/policypilot/`.

## Commands
- Install: `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`
- Tests (offline, no API key): `.venv/bin/pytest -q`
- Retrieval benchmark: `.venv/bin/python eval/run_eval.py` (needs PDFs in `data/raw/`; writes `eval/results.md`)
- UI: `.venv/bin/streamlit run app.py`

## Conventions
- Claude calls live only in `llm.py`. Default model `claude-opus-5-5`; override with `POLICYPILOT_MODEL` / `POLICYPILOT_EFFORT`.
- Always check `stop_reason == "refusal"` before reading content.
- Chunk ids must stay unique; titles look like `"EU AI Act, Article 6"` — the eval matches on them.
- Tests must not call the network or the API: inject a fake client.
- `data/raw/` and `.index/` are gitignored (large / regenerated).
