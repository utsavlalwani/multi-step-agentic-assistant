# the FastAPI Service

import os, sys, json, uuid, asyncio
from contextlib import asynccontextmanager

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from typing import Optional
from langchain_core.messages import HumanMessage
from src.agent.graph import agent_graph
from src.agent.tools import setup_demo_db, DB_PATH
from src.monitoring.tracker import RequestMonitor, latency_stats
from dotenv import load_dotenv
from langfuse.langchain import CallbackHandler

load_dotenv()


def get_langfuse_handler():
    return CallbackHandler(
        public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_demo_db()
    yield


app = FastAPI(
    title="LangGraph Multi-Step Agent API",
    description="Stateful agentic assistant with web search, SQL lookup, and calculator tools.",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class QueryResponse(BaseModel):
    question: str
    answer: str
    tools_used: list
    confidence: str
    follow_up_suggestions: list
    reflection_count: int
    total_cost_usd: float
    latency_ms: float
    node_timings: dict


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    monitor = RequestMonitor()
    request_id = str(uuid.uuid4())
    try:
        initial_state = {
            "messages": [HumanMessage(content=request.question)],
            "reflection_count": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
            "node_timings": {},
        }

        langfuse_handler = get_langfuse_handler()

        final_state = await asyncio.wait_for(
            run_in_threadpool(
                lambda: agent_graph.invoke(initial_state, config={"callbacks": [langfuse_handler]})
            ),
            timeout=60.0,
        )

        try:
            structured = json.loads(final_state["final_answer"])
        except (json.JSONDecodeError, TypeError):
            structured = {
                "answer": final_state.get("final_answer", "No Answer Generated"),
                "tools_used": [],
                "confidence": "low",
                "follow_up_suggestions": []
            }

        log = monitor.log_request(request.question, final_state, request_id=request_id)

        return QueryResponse(
            question=request.question,
            answer=structured.get("answer", ""),
            tools_used=structured.get("tools_used", []),
            confidence=structured.get("confidence", "medium"),
            follow_up_suggestions=structured.get("follow_up_suggestions", []),
            reflection_count=final_state.get("reflection_count", 0),
            total_cost_usd=final_state.get("total_cost_usd", 0.0),
            latency_ms=log["latency_ms"],
            node_timings=final_state.get("node_timings", {})
        )

    except Exception as e:
        _empty = {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
            "reflection_count": 0,
            "node_timings": {},
        }
        monitor.log_request(request.question, _empty, request_id=request_id, status="error")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    db_ok = DB_PATH.exists()
    api_key_set = bool(os.getenv("GROQ_API_KEY"))
    return {
        "status": "ok" if db_ok and api_key_set else "degraded",
        "db": "ok" if db_ok else "not found",
        "groq_api_key": "set" if api_key_set else "missing",
        "tools": ["web_search", "sql_lookup", "calculator"],
    }


@app.get("/metrics")
async def metrics():
    return latency_stats.snapshot()
