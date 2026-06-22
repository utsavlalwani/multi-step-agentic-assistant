# assembles nodes + edges into runnable graph

"""
Graph Assembly -- This is where LangGraph's power becomes visible -- we can see the logic flow.
"""

from langgraph.graph import StateGraph, START, END
from .state import AgentState
from .nodes import reasoner_node, tool_node, reflect_node, format_node

MAX_REFLECTIONS = 2


def should_use_tool(state: AgentState) -> str:
    """
    This is the Conditional Edge of the graph after the Reasoner Node.
    It Reads the last message -- if that last message has tool calls, then we route to tools.
    Otherwise, we route to reflect.
    """
    last_message = state.messages[-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "reflect"


def should_loop_or_finish(state: AgentState) -> str:
    """
    This is the Conditional Edge after the Reflect Node.
    If the reflection said "needs_improvement" AND we haven't hit the max reflection count, then we loop back to the reasoner.
    Otherwise, we proceed to formatting the final answer.

    Cap prevents infinite reflection loops and unbounded cost.
    """
    # Checking the Last Message for the Reflection feedback signal.
    last_msg = state.messages[-1]
    reflection_was_negative = (
        hasattr(last_msg, "content") and "[Reflection Feedback]" in str(last_msg.content)
    )

    if reflection_was_negative and state.reflection_count < MAX_REFLECTIONS:
        return "reasoner"  # i.e., looping back

    return "format"  # i.e, proceeding to output


def build_agent_graph() -> StateGraph:
    """Assemble nodes and edges into a compiled LangGraph."""
    graph = StateGraph(AgentState)

    # Registering all the Nodes
    graph.add_node("reasoner", reasoner_node)
    graph.add_node("tools", tool_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("format", format_node)

    # Fixed Edges
    graph.add_edge(START, "reasoner")  # We always start at the reasoner
    graph.add_edge("tools", "reasoner")  # Since after tool's execution, we go back to the reasoner

    # Conditional edges -- the routing logic lives here
    graph.add_conditional_edges(
        "reasoner",  # from this node,
        should_use_tool,  # we call this function to decide,
        {
            "tools": "tools",  # if returns "tools", then we go to the tools node
            "reflect": "reflect",  # if returns "reflect", then we go to the reflect node
        }
    )

    graph.add_conditional_edges(
        "reflect",  # from this node,
        should_loop_or_finish,  # we call this function to decide,
        {
            "reasoner": "reasoner",  # if returns "reasoner", then we loop back
            "format": "format",  # if returns "format", then we proceed to output
        }
    )

    graph.add_edge("format", END)  # format is always the last node

    return graph.compile()


# Singleton -- so compiled once, reused across all requests
agent_graph = build_agent_graph()



