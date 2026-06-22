# AgentState -- it's the single object passed through every node

from typing import List, Optional, Annotated
from pydantic import BaseModel, Field, ConfigDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    """State object passed through every node in the graph."""

    # Annotates[X, add_messages] tells LangGraph: when this field is updated, then append rather than replace
    messages: Annotated[List[BaseMessage], add_messages]

    # How many times the reflection loop has run -- it's a tracker used to prevent infinite loops (hard cap at 2 reflections)
    reflection_count: int = 0

    # Final structured answer -- to be only set by the 'format' node
    final_answer: Optional[str] = None

    # Monitoring fields -- to be updated throughout the run
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    node_timings: dict = Field(default_factory=dict)

