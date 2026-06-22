# LangGraph Multi-Step Agent

A stateful LangGraph agent exposed as a FastAPI service. The agent uses a
reflect-and-revise loop to self-correct answers before responding, backed by
three tools: web search, SQL lookup, and a sandboxed calculator.

## Setup

```bash
cp .env.example .env      # populate GROQ_API_KEY and Langfuse keys
pip install -r requirements.txt
uvicorn src.api.app:app --reload --port 8000
```

## Usage

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is 18% GST on a product costing 1299?"}'
```

Response includes `answer`, `tools_used`, `confidence`, `follow_up_suggestions`,
`reflection_count`, `total_cost_usd`, `latency_ms`, and `node_timings`.

## Architecture

```
START → reasoner → [tool_calls?]
                     ├─ yes → tools → reasoner (loop)
                     └─ no  → reflect → [needs_improvement AND count < 2?]
                                          ├─ yes → reasoner (loop back)
                                          └─ no  → format → END
```

## Running tests

```bash
pytest tests/ -m "not integration"          # unit tests only (no API key needed)
pytest tests/ -m integration                # requires GROQ_API_KEY
```

## Docker

```bash
docker-compose up --build
```
