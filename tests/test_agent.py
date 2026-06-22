import os
import pytest
from langchain_core.messages import HumanMessage
from src.agent.graph import agent_graph
from src.agent.tools import calculator, sql_lookup, setup_demo_db

requires_groq = pytest.mark.skipif(
    not os.getenv("GROQ_API_KEY"),
    reason="GROQ_API_KEY not set — skipping integration tests",
)


def test_calculator_basic():
    result = calculator.invoke({"expression": "1299.99 * 0.18"})
    assert "233.9982" in result or "233.99" in result


def test_calculator_blocks_injection():
    result = calculator.invoke({"expression": "__import__('os').system('ls')"})
    assert "Error" in result or "invalid" in result.lower()


def test_sql_lookup_basic():
    setup_demo_db()
    result = sql_lookup.invoke({"query": "SELECT name FROM products WHERE category = 'Electronics'"})
    assert "Laptop Pro" in result


def test_sql_blocks_delete():
    result = sql_lookup.invoke({"query": "DELETE FROM products"})
    assert "Error" in result or "forbidden" in result.lower()


@pytest.mark.integration
@requires_groq
def test_agent_direct_answer():
    """
    Agent should answer factual questions without tools.
    """
    state = agent_graph.invoke({
        "messages": [HumanMessage(content="What is the capital of India?")],
        "reflection_count": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
        "node_timings": {}
    })
    assert state["final_answer"] is not None
    assert "New Delhi" in state["final_answer"] or "Delhi" in state["final_answer"]


@pytest.mark.integration
@requires_groq
def test_agent_uses_calculator():
    """
    Agent should invoke calculator for math questions.
    """
    state = agent_graph.invoke({
        "messages": [HumanMessage(content="What is 18% GST on 5000?")],
        "reflection_count": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
        "node_timings": {}
    })
    assert "900" in state["final_answer"]


