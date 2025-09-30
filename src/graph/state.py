from typing import TypedDict, List, Dict, Any, Optional
from ..constants import (
    STATE_QUESTION, STATE_TABLE_ID, STATE_SCHEMA, STATE_SQL_QUERY,
    STATE_QUERY_RESULTS, STATE_VISUALIZATION_CODE, STATE_PLOTLY_FIGURE,
    STATE_EXECUTIVE_SUMMARY, STATE_ERROR
)


class AnalystState(TypedDict):
    """State for the agentic data analyst workflow."""
    question: str
    table_id: str
    schema: str
    sql_query: str
    query_results: List[Dict[str, Any]]
    visualization_code: str
    plotly_figure: Any
    executive_summary: str
    error: Optional[str]
    process_steps: List[Dict[str, Any]]


def create_initial_state(question: str, table_id: str) -> AnalystState:
    """Create initial state for the workflow."""
    return AnalystState(
        question=question,
        table_id=table_id,
        schema="",
        sql_query="",
        query_results=[],
        visualization_code="",
        plotly_figure=None,
        executive_summary="",
        error=None,
        process_steps=[]
    )


def update_state(state: AnalystState, **updates) -> AnalystState:
    """Update state with new values."""
    updated_state = state.copy()
    for key, value in updates.items():
        if key in state:
            updated_state[key] = value
    return updated_state


def has_error(state: AnalystState) -> bool:
    """Check if state has an error."""
    return state.get(STATE_ERROR) is not None


def clear_error(state: AnalystState) -> AnalystState:
    """Clear error from state."""
    return update_state(state, error=None)


def set_error(state: AnalystState, error_message: str) -> AnalystState:
    """Set error in state."""
    return update_state(state, error=error_message)


def add_process_step(
    state: AnalystState, 
    step_name: str, 
    status: str, 
    details: str = "",
    duration: float = None,
    tool_calls: List[str] = None
) -> AnalystState:
    """Add a process step to the state."""
    from datetime import datetime
    
    step = {
        "step_name": step_name,
        "status": status,  # "started", "completed", "failed"
        "details": details,
        "timestamp": datetime.now().isoformat(),
        "duration": duration,
        "tool_calls": tool_calls or []
    }
    
    new_steps = state.get("process_steps", []).copy()
    new_steps.append(step)
    
    return update_state(state, process_steps=new_steps)


def update_last_step(
    state: AnalystState, 
    status: str, 
    details: str = "",
    duration: float = None,
    tool_calls: List[str] = None
) -> AnalystState:
    """Update the last process step."""
    from datetime import datetime
    
    steps = state.get("process_steps", []).copy()
    if not steps:
        return state
    
    last_step = steps[-1].copy()
    last_step["status"] = status
    if details:
        last_step["details"] = details
    if duration is not None:
        last_step["duration"] = duration
    if tool_calls:
        last_step["tool_calls"] = tool_calls
    last_step["updated"] = datetime.now().isoformat()
    
    steps[-1] = last_step
    return update_state(state, process_steps=steps)