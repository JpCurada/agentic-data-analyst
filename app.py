import streamlit as st
import pandas as pd
import logging
import os
from typing import Dict, Any, Optional, List

from src.graph.workflow import AnalystWorkflow
from src.tools.bigquery_tool import BigQueryTool
from src.memory.conversation_memory import ConversationMemory
from src.constants import (
    PAGE_TITLE, PAGE_ICON, MAX_ROWS_DISPLAY
)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_page():
    """Setup Streamlit page configuration."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title(PAGE_TITLE)
    st.markdown("Transform natural language questions into SQL queries, execute them on BigQuery, and generate visualizations with AI-powered analysis.")


def setup_sidebar() -> Dict[str, Any]:
    """Setup sidebar with configuration options."""
    st.sidebar.header("Configuration")
    
    # API Key input
    api_key = st.sidebar.text_input(
        "Google API Key",
        type="password",
        help="Enter your Google API key for Gemini"
    )
    
    # BigQuery Project ID
    project_id = st.sidebar.text_input(
        "BigQuery Project ID",
        help="Enter your Google Cloud Project ID"
    )
    
    # Dataset and table selection
    dataset_id = st.sidebar.text_input(
        "Dataset ID",
        help="Enter the BigQuery dataset ID"
    )
    
    table_name = st.sidebar.text_input(
        "Table Name",
        help="Enter the table name"
    )
    
    # Construct full table ID
    table_id = ""
    if project_id and dataset_id and table_name:
        table_id = f"{project_id}.{dataset_id}.{table_name}"
    
    return {
        "api_key": api_key,
        "project_id": project_id,
        "dataset_id": dataset_id,
        "table_name": table_name,
        "table_id": table_id
    }


def validate_configuration(config: Dict[str, Any]) -> tuple[bool, str]:
    """Validate the configuration."""
    if not config["api_key"]:
        return False, "Please enter your Google API key"
    
    if not config["project_id"]:
        return False, "Please enter your BigQuery Project ID"
    
    if not config["dataset_id"]:
        return False, "Please enter the Dataset ID"
    
    if not config["table_name"]:
        return False, "Please enter the Table Name"
    
    return True, ""


def display_table_info(bigquery_tool: BigQueryTool, table_id: str):
    """Display table information in sidebar."""
    with st.sidebar.expander("Table Information"):
        try:
            # Get table schema
            schema = bigquery_tool.get_table_schema(table_id)
            st.text_area("Schema", schema, height=200)
            
            # Get sample data
            sample_data = bigquery_tool.get_table_preview(table_id, limit=3)
            if sample_data:
                df = pd.DataFrame(sample_data)
                st.write("Sample Data:")
                st.dataframe(df)
                
        except Exception as e:
            st.error(f"Could not retrieve table information: {e}")


def display_sample_questions():
    """Display sample questions for user guidance."""
    st.sidebar.markdown("### Sample Questions")
    
    sample_questions = [
        "What is the total sales by region?",
        "Show me the trend of revenue over time",
        "Which product category has the highest profit margin?",
        "What is the average order value by customer segment?",
        "How many customers made purchases last month?"
    ]
    
    for question in sample_questions:
        if st.sidebar.button(question, key=f"sample_{hash(question)}"):
            st.session_state.question = question


def display_conversation_history():
    """Display conversation history in sidebar."""
    if 'conversation_memory' not in st.session_state:
        return
    
    memory = st.session_state.conversation_memory
    
    if not memory.has_context():
        return
    
    with st.sidebar.expander("Conversation History", expanded=False):
        # Show conversation summary
        summary = memory.get_conversation_summary()
        st.text_area("Session Summary", summary, height=100)
        
        # Show recent conversations
        history = memory.conversation_history[-5:]  # Last 5 conversations
        
        if history:
            st.markdown("**Recent Questions:**")
            for i, turn in enumerate(reversed(history), 1):
                status_icon = "Success" if turn.success else "Failed"
                with st.container():
                    st.markdown(f"[{status_icon}] **Q{len(history)-i+1}:** {turn.question[:50]}...")
                    if st.button(f"Reuse Q{len(history)-i+1}", key=f"reuse_{turn.timestamp}"):
                        st.session_state.question = turn.question
        
        # Clear history button
        if st.button("Clear History", key="clear_history"):
            memory.clear_history()
            st.rerun()


def display_follow_up_suggestions(workflow, question: str, table_id: str):
    """Display follow-up question suggestions."""
    if not question or not table_id:
        return
    
    suggestions = workflow.get_follow_up_suggestions(question, table_id)
    
    if suggestions:
        st.markdown("### Follow-up Suggestions")
        
        cols = st.columns(min(len(suggestions), 3))
        for i, suggestion in enumerate(suggestions):
            with cols[i % 3]:
                if st.button(suggestion, key=f"followup_{i}_{hash(suggestion)}"):
                    st.session_state.question = suggestion
                    st.rerun()


def display_process_steps(process_steps: List[Dict[str, Any]]):
    """Display the step-by-step agent process."""
    with st.expander("Agent Process Steps", expanded=False):
        st.markdown("**Step-by-step breakdown of the agent's thought process and tool calls:**")
        
        for i, step in enumerate(process_steps, 1):
            step_name = step.get('step_name', 'Unknown Step')
            status = step.get('status', 'unknown')
            details = step.get('details', '')
            duration = step.get('duration')
            tool_calls = step.get('tool_calls', [])
            timestamp = step.get('timestamp', '')
            
            # Status indicator
            if status == 'completed':
                status_color = 'green'
                status_icon = 'Success'
            elif status == 'failed':
                status_color = 'red'
                status_icon = 'Failed'
            elif status == 'started':
                status_color = 'orange'
                status_icon = 'In Progress'
            else:
                status_color = 'gray'
                status_icon = 'Unknown'
            
            # Create step container
            with st.container():
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.markdown(f"**Step {i}: {step_name}**")
                    if details:
                        st.write(details)
                
                with col2:
                    st.markdown(f"<span style='color: {status_color}'>[{status_icon}]</span>", 
                              unsafe_allow_html=True)
                    if duration:
                        st.write(f"Duration: {duration:.2f}s")
                
                # Show tool calls if available
                if tool_calls:
                    st.markdown("**Tools Used:**")
                    for tool in tool_calls:
                        st.write(f"• {tool}")
                
                # Show timestamp
                if timestamp:
                    st.caption(f"Timestamp: {timestamp}")
                
                # Add separator except for last step
                if i < len(process_steps):
                    st.markdown("---")
        
        # Summary statistics
        st.markdown("### Process Summary")
        
        total_duration = sum(step.get('duration', 0) for step in process_steps if step.get('duration'))
        completed_steps = sum(1 for step in process_steps if step.get('status') == 'completed')
        failed_steps = sum(1 for step in process_steps if step.get('status') == 'failed')
        
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        
        with summary_col1:
            st.metric("Total Duration", f"{total_duration:.2f}s")
        
        with summary_col2:
            st.metric("Completed Steps", completed_steps)
        
        with summary_col3:
            st.metric("Failed Steps", failed_steps)
        
        # Collect all unique tools used
        all_tools = set()
        for step in process_steps:
            all_tools.update(step.get('tool_calls', []))
        
        if all_tools:
            st.markdown("**All Tools Used in This Analysis:**")
            tools_text = ", ".join(sorted(all_tools))
            st.write(tools_text)


def run_analysis(workflow: AnalystWorkflow, question: str, table_id: str):
    """Run the analysis workflow."""
    with st.spinner("Analyzing your question..."):
        try:
            # Execute workflow
            result = workflow.run(question, table_id)
            
            # Store result in session state
            st.session_state.analysis_result = result
            
            return result
            
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            logger.error(f"Analysis failed: {e}")
            return None


def display_results(result: Dict[str, Any]):
    """Display analysis results."""
    if not result:
        return
    
    # Check for errors
    if result.get('error'):
        st.error(f"Analysis Error: {result['error']}")
        return
    
    # Show context indicator if memory was used
    if 'conversation_memory' in st.session_state and st.session_state.conversation_memory.has_context():
        st.info("This analysis used context from previous conversations to provide more informed results.")
    
    # Display executive summary
    st.header("Executive Summary")
    if result.get('executive_summary'):
        st.info(result['executive_summary'])
    else:
        st.warning("No executive summary available")
    
    # Display visualization
    st.header("Visualization")
    if result.get('plotly_figure'):
        st.plotly_chart(result['plotly_figure'], use_container_width=True)
    else:
        st.warning("No visualization available")
    
    # Display SQL query (collapsible)
    with st.expander("SQL Query"):
        if result.get('sql_query'):
            st.code(result['sql_query'], language='sql')
            
            # Copy button
            if st.button("Copy SQL"):
                st.code(result['sql_query'])
                st.success("SQL copied to clipboard (use Ctrl+C)")
        else:
            st.warning("No SQL query available")
    
    # Display raw data (collapsible)
    with st.expander("Raw Data"):
        if result.get('query_results'):
            df = pd.DataFrame(result['query_results'])
            
            # Show data info
            st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
            
            # Display data with pagination
            if len(df) > MAX_ROWS_DISPLAY:
                st.warning(f"Showing first {MAX_ROWS_DISPLAY} rows of {len(df)} total rows")
                df_display = df.head(MAX_ROWS_DISPLAY)
            else:
                df_display = df
            
            st.dataframe(df_display, use_container_width=True)
            
            # Download button
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="analysis_results.csv",
                mime="text/csv"
            )
        else:
            st.warning("No data available")
    
    # Display visualization code (collapsible)
    if result.get('visualization_code'):
        with st.expander("Visualization Code"):
            st.code(result['visualization_code'], language='python')
    
    # Display step-by-step process
    if result.get('process_steps'):
        display_process_steps(result['process_steps'])


def main():
    """Main application function."""
    setup_page()
    
    # Setup sidebar configuration
    config = setup_sidebar()
    
    # Validate configuration
    is_valid, error_msg = validate_configuration(config)
    
    if not is_valid:
        st.warning(error_msg)
        st.info("Please configure the settings in the sidebar to get started.")
        return
    
    # Initialize conversation memory
    if 'conversation_memory' not in st.session_state:
        st.session_state.conversation_memory = ConversationMemory()
    
    # Initialize workflow
    try:
        workflow = AnalystWorkflow(
            project_id=config["project_id"],
            api_key=config["api_key"],
            conversation_memory=st.session_state.conversation_memory
        )
        
        # Display table information
        bigquery_tool = BigQueryTool(config["project_id"])
        display_table_info(bigquery_tool, config["table_id"])
        
    except Exception as e:
        st.error(f"Failed to initialize workflow: {e}")
        return
    
    # Display sample questions and conversation history
    display_sample_questions()
    display_conversation_history()
    
    # Main input area
    st.header("Ask Your Question")
    
    # Initialize question in session state
    if 'question' not in st.session_state:
        st.session_state.question = ""
    
    # Question input
    question = st.text_area(
        "Enter your question about the data:",
        value=st.session_state.question,
        height=100,
        placeholder="e.g., What is the total revenue by product category?"
    )
    
    # Analysis button
    col1, col2 = st.columns([1, 4])
    
    with col1:
        analyze_button = st.button(
            "Analyze",
            type="primary",
            disabled=not question.strip()
        )
    
    with col2:
        if st.button("Clear Results"):
            if 'analysis_result' in st.session_state:
                del st.session_state.analysis_result
            st.rerun()
    
    # Run analysis
    if analyze_button and question.strip():
        st.session_state.question = question
        result = run_analysis(workflow, question, config["table_id"])
    
    # Display results
    if 'analysis_result' in st.session_state:
        st.markdown("---")
        display_results(st.session_state.analysis_result)
        
        # Show follow-up suggestions after results
        if st.session_state.analysis_result and not st.session_state.analysis_result.get('error'):
            display_follow_up_suggestions(workflow, question, config["table_id"])


if __name__ == "__main__":
    main()