# every node function in the graph.

"""
Each function here is one node in the graph. Nodes receive the state, do the work, return a partial state update.
"""

import json, re, time, os, logging
from functools import lru_cache
from typing import Dict
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

from .state import AgentState
from .tools import ALL_TOOLS
from .prompts import reasoner_prompt, reflection_prompt, format_prompt

load_dotenv()

logger = logging.getLogger(__name__)

# Groq llama-3.1-8b-instant pricing (per 1M tokens)
INPUT_COST_PER_1M = 0.05
OUTPUT_COST_PER_1M = 0.08


@lru_cache(maxsize=1)
def _get_llm():
    return ChatGroq(model="llama-3.1-8b-instant", temperature=0)


@lru_cache(maxsize=1)
def _get_llm_with_tools():
    return _get_llm().bind_tools(ALL_TOOLS)


def _track_cost(state: AgentState, response) -> Dict:
    """
    Extracts the Token Usage from LLM Response and Accumulates the Cost.
    """
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return {}

    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    cost = (input_tokens / 1_000_000 * INPUT_COST_PER_1M + output_tokens / 1_000_000 * OUTPUT_COST_PER_1M)

    return {
        "total_input_tokens": state.total_input_tokens + input_tokens,
        "total_output_tokens": state.total_output_tokens + output_tokens,
        "total_cost_usd": round(state.total_cost_usd + cost, 6),
    }


# --- Node-1: Reasoner ---------------------------------------------------------
def reasoner_node(state: AgentState) -> Dict:
    """
    This is the brain of the agent. The LLM sees the full message history and either:
    (a) returns a direct answer (no tool_calls in response), or
    (b) requests one or more tool calls (tool_calls in response)
    """

    start = time.time()
    chain = reasoner_prompt | _get_llm_with_tools()

    response = chain.invoke({"messages": state.messages})

    timings = {**state.node_timings, "reasoner": round(time.time() - start, 3)}

    return {
        "messages": [response],
        "node_timings": timings,
        **_track_cost(state, response),
    }


# --- Node-2: Tool Executor ----------------------------------------------
def tool_node(state: AgentState) -> Dict:
    """
    Executes whatever tool(s) the reasoner requested.

    The last message in the state is always an AIMessage with tool_calls.
    We iterate over each call, executing the matching tool, and return the ToolMessages -- which then get appended to the state.messages.
    """
    tool_map = {t.name: t for t in ALL_TOOLS}

    last_message = state.messages[-1]  # The latest AIMessage with tool_calls.
    tool_results = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        logger.info("Calling tool %s with args: %s", tool_name, tool_args)

        if tool_name not in tool_map:
            result = f"Error: Unknown tool '{tool_name}'"
        else:
            try:
                result = tool_map[tool_name].invoke(tool_args)
            except Exception as e:
                result = f"Tool error: {str(e)}"

        # the ToolMessage links back to the specific tool_call_id, so the LLM knows which call produced which result
        tool_results.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"],
                name=tool_name
            )
        )

    return {"messages": tool_results}


# --- Node-3: Reflect -----------------------------------------------------------
def reflect_node(state: AgentState) -> Dict:
    """
    The LLM critiques its own last answer.
    If quality == "needs_improvement" AND reflection_count < 2, the router will send the agent back to the reasoner.
    If quality == "good" or we've reflected too many times, then we move it to format.

    Caps reflection at 2 iterations to bound cost.
    """

    start = time.time()
    chain = reflection_prompt | _get_llm()

    response = chain.invoke({"messages": state.messages})

    # Parsing the JSON verdict from the reflection response
    try:
        verdict = json.loads(response.content)
    except json.JSONDecodeError:
        # If reflection itself fails to parse, then we just proceed to format
        verdict = {"quality": "good", "reason": "reflection parse failed"}

    # Adding the reflection verdict to the messages so that the reasoner sees it if we loop back
    reflection_msg = HumanMessage(
        content=f"[Reflection Feedback]: {verdict.get('suggestion', 'Answer needs improvement.')}"
    ) if verdict.get("quality") == "needs_improvement" else AIMessage(
        content="[Reflection]: Answer quality verified."
    )

    timings = {**state.node_timings, "reflect": round(time.time() - start, 3)}
    return {
        "messages": [reflection_msg],
        "reflection_count": state.reflection_count + 1,
        "node_timings": timings,
        **_track_cost(state, response)
    }


# --- Node-4: Format ---------------------------------------------
def format_node(state: AgentState) -> Dict:
    """
    Enforces structured output via prompt instruction, regex de-fencing, and Pydantic validation.
    """
    start = time.time()
    chain = format_prompt | _get_llm()

    # Layer - 1
    response = chain.invoke({"messages": state.messages})

    # Layer - 2: Regex cleanup -- stripping the markdown code fences if present. LLMs sometimes wrap JSON in ```json ... ``` despite instructions
    raw = response.content.strip()
    raw = re.sub(r'^```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```$', '', raw)

    # Layer - 3: Validating with Pydantic
    try:
        from pydantic import BaseModel
        from typing import List

        class StructuredResponse(BaseModel):
            answer: str
            tools_used: List[str] = []
            confidence: str = "medium"
            follow_up_suggestions: List[str] = []

        parsed = StructuredResponse.model_validate_json(raw)
        final = parsed.model_dump_json(indent=2)

    except Exception:
        # Graceful Fallback -- return raw if Pydantic validation fails
        final = raw

    timings = {**state.node_timings, "format": round(time.time() - start, 3)}
    return {
        "final_answer": final,
        "node_timings": timings,
        **_track_cost(state, response)
    }
