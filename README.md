# billing-reconciliation-agent

A conversational agent that finds revenue leakage between billing plans and invoices, proposes fixes
(make-good invoice, credit memo or plan amendment) and applies them to a sandbox **only after a human
clicks Approve**. Built with LangGraph, OpenAI and Streamlit. The data is a small synthetic sample.

## Design

- **The LLM never calculates.** A deterministic engine (`agent/engine.py`) builds each plan's expected
  billing schedule, converts currencies, nets existing credit memos and returns findings with evidence.
  The model picks tools and explains the results.
- **LangGraph flow** (`agent/graph.py`): `answer` → routed by tool name → `investigate` / `propose` /
  `approve` (interrupt) / `explain`. State is checkpointed per `thread_id`.
- **Human approval enforced in code:** proposals are only drafts; `apply()` refuses anything not
  approved; only the Approve button resumes the interrupt; rollbacks need approval too. Every event goes
  to an audit log.

## Run

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
cp .example.env .env            # add OPENAI_API_KEY
.venv/bin/python -m pytest -q   # 25 tests, no API calls
.venv/bin/streamlit run app.py
```

Try: *Scan all plans for revenue leakage*, then *Fix the Northwind issue* → **Approve**, then *Roll back the fix*.
