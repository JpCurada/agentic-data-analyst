import logging
from typing import Dict, Any, List
import pandas as pd
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI

from .state import AnalystState, update_state, has_error, set_error, add_process_step, update_last_step
from ..agents.sql_agent import SQLAgent
from ..agents.plotly_agent import PlotlyAgent
from ..tools.bigquery_tool import BigQueryTool
from ..prompts.templates import PromptTemplates, format_prompt
from ..memory.conversation_memory import ConversationMemory
from ..memory.context_retriever import ContextRetriever
from ..constants import (
    GEMINI_MODEL, TEMPERATURE, QUERY_EXECUTION_ERROR, VISUALIZATION_ERROR
)


class AnalystWorkflow:
    """LangGraph workflow for the agentic data analyst."""
    
    def __init__(
        self, 
        project_id: str, 
        api_key: str,
        conversation_memory: ConversationMemory = None
    ):
        """Initialize the workflow."""
        self.logger = logging.getLogger(__name__)
        
        # Initialize memory
        self.conversation_memory = conversation_memory or ConversationMemory()
        self.context_retriever = ContextRetriever(self.conversation_memory)
        
        # Initialize tools and agents
        self.bigquery_tool = BigQueryTool(project_id)
        self.sql_agent = SQLAgent(self.bigquery_tool, api_key, self.context_retriever)
        self.plotly_agent = PlotlyAgent(api_key)
        
        # Initialize LLM for summary generation
        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            temperature=TEMPERATURE,
            google_api_key=api_key
        )
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AnalystState)
        
        # Add nodes
        workflow.add_node("retrieve_schema", self._retrieve_schema_node)
        workflow.add_node("generate_sql", self._generate_sql_node)
        workflow.add_node("execute_query", self._execute_query_node)
        workflow.add_node("create_visualization", self._create_visualization_node)
        workflow.add_node("generate_summary", self._generate_summary_node)
        workflow.add_node("handle_error", self._handle_error_node)
        
        # Define edges
        workflow.set_entry_point("retrieve_schema")
        
        # Schema → SQL generation
        workflow.add_conditional_edges(
            "retrieve_schema",
            self._check_schema_success,
            {
                "continue": "generate_sql",
                "error": "handle_error"
            }
        )
        
        # SQL generation → Query execution
        workflow.add_conditional_edges(
            "generate_sql",
            self._check_sql_success,
            {
                "continue": "execute_query",
                "error": "handle_error"
            }
        )
        
        # Query execution → Visualization or Summary
        workflow.add_conditional_edges(
            "execute_query",
            self._should_visualize,
            {
                "visualize": "create_visualization",
                "skip": "generate_summary",
                "error": "handle_error"
            }
        )
        
        # Visualization → Summary
        workflow.add_edge("create_visualization", "generate_summary")
        
        # Summary → End
        workflow.add_edge("generate_summary", END)
        
        # Error handling → End
        workflow.add_edge("handle_error", END)
        
        return workflow.compile()
    
    def _retrieve_schema_node(self, state: AnalystState) -> AnalystState:
        """Node to retrieve table schema."""
        import time
        start_time = time.time()
        
        # Add process step
        state = add_process_step(
            state, 
            "Schema Retrieval", 
            "started", 
            f"Retrieving schema for table: {state['table_id']}"
        )
        
        try:
            self.logger.info(f"Retrieving schema for table: {state['table_id']}")
            
            # Get enhanced schema with sample data
            schema = self.sql_agent.get_schema_with_sample(state['table_id'])
            
            duration = time.time() - start_time
            state = update_last_step(
                state, 
                "completed", 
                f"Successfully retrieved schema with {len(schema.split('\\n'))} fields",
                duration,
                ["BigQuery Schema API", "Sample Data Retrieval"]
            )
            
            return update_state(state, schema=schema)
            
        except Exception as e:
            error_msg = f"Failed to retrieve schema: {str(e)}"
            self.logger.error(error_msg)
            
            duration = time.time() - start_time
            state = update_last_step(state, "failed", error_msg, duration)
            return set_error(state, error_msg)
    
    def _generate_sql_node(self, state: AnalystState) -> AnalystState:
        """Node to generate SQL query."""
        import time
        start_time = time.time()
        
        # Add process step
        state = add_process_step(
            state, 
            "SQL Generation", 
            "started", 
            f"Generating SQL for question: {state['question']}"
        )
        
        try:
            self.logger.info(f"Generating SQL for question: {state['question']}")
            
            # Check if using context
            context_tools = []
            if hasattr(self.sql_agent, 'context_retriever') and self.sql_agent.context_retriever:
                context_tools.append("Conversation Context Retrieval")
            
            result = self.sql_agent.generate_sql(
                state['question'],
                state['table_id'],
                state['schema']
            )
            
            duration = time.time() - start_time
            
            if result['success']:
                state = update_last_step(
                    state, 
                    "completed", 
                    f"Generated SQL query with {result.get('attempt', 1)} attempt(s)",
                    duration,
                    context_tools + ["LLM Query Generation", "SQL Validation"]
                )
                return update_state(state, sql_query=result['sql_query'])
            else:
                state = update_last_step(state, "failed", result['error'], duration)
                return set_error(state, result['error'])
                
        except Exception as e:
            error_msg = f"SQL generation failed: {str(e)}"
            self.logger.error(error_msg)
            duration = time.time() - start_time
            state = update_last_step(state, "failed", error_msg, duration)
            return set_error(state, error_msg)
    
    def _execute_query_node(self, state: AnalystState) -> AnalystState:
        """Node to execute SQL query."""
        import time
        start_time = time.time()
        
        # Add process step
        state = add_process_step(
            state, 
            "Query Execution", 
            "started", 
            "Executing SQL query on BigQuery"
        )
        
        try:
            self.logger.info("Executing SQL query")
            
            results = self.bigquery_tool.execute_query(state['sql_query'])
            
            duration = time.time() - start_time
            state = update_last_step(
                state, 
                "completed", 
                f"Query executed successfully, returned {len(results)} rows",
                duration,
                ["BigQuery Execution", "Data Type Conversion", "Result Limiting"]
            )
            
            return update_state(state, query_results=results)
            
        except Exception as e:
            error_msg = f"{QUERY_EXECUTION_ERROR}: {str(e)}"
            self.logger.error(error_msg)
            duration = time.time() - start_time
            state = update_last_step(state, "failed", error_msg, duration)
            return set_error(state, error_msg)
    
    def _create_visualization_node(self, state: AnalystState) -> AnalystState:
        """Node to create data visualization."""
        import time
        start_time = time.time()
        
        # Add process step
        state = add_process_step(
            state, 
            "Visualization Creation", 
            "started", 
            "Generating data visualization using Plotly"
        )
        
        try:
            self.logger.info("Creating visualization")
            
            viz_result = self.plotly_agent.create_visualization(
                state['query_results'],
                state['question']
            )
            
            duration = time.time() - start_time
            
            if viz_result['success']:
                state = update_last_step(
                    state, 
                    "completed", 
                    "Visualization created successfully",
                    duration,
                    ["Data Analysis", "Chart Type Selection", "Plotly Code Generation", "Code Execution"]
                )
                return update_state(
                    state,
                    plotly_figure=viz_result['figure'],
                    visualization_code=viz_result['code']
                )
            else:
                # Don't fail the entire workflow for visualization errors
                self.logger.warning(f"Visualization failed: {viz_result['error']}")
                state = update_last_step(
                    state, 
                    "failed", 
                    f"Visualization failed: {viz_result['error']}, using fallback",
                    duration,
                    ["Fallback Visualization"]
                )
                return update_state(
                    state,
                    plotly_figure=None,
                    visualization_code=""
                )
                
        except Exception as e:
            # Don't fail the entire workflow for visualization errors
            self.logger.warning(f"Visualization creation failed: {e}")
            duration = time.time() - start_time
            state = update_last_step(state, "failed", f"Visualization failed: {e}", duration)
            return update_state(
                state,
                plotly_figure=None,
                visualization_code=""
            )
    
    def _generate_summary_node(self, state: AnalystState) -> AnalystState:
        """Node to generate executive summary."""
        import time
        start_time = time.time()
        
        # Add process step
        state = add_process_step(
            state, 
            "Executive Summary", 
            "started", 
            "Generating executive summary with contextual insights"
        )
        
        try:
            self.logger.info("Generating executive summary")
            
            # Prepare data summary
            data_summary = self._create_data_summary(state['query_results'])
            
            # Check if we should use context-aware summary
            tools_used = ["Data Analysis", "Statistical Summary"]
            
            if self.conversation_memory.has_context():
                # Use context-aware summary
                context = self.context_retriever.get_context_for_prompt(
                    state['question'], state['table_id']
                )
                summary_prompt = format_prompt(
                    PromptTemplates.get_context_aware_summary_prompt(),
                    question=state['question'],
                    sql_query=state['sql_query'],
                    data_summary=data_summary,
                    context=context
                )
                tools_used.append("Conversation Context Analysis")
            else:
                # Use standard summary
                summary_prompt = format_prompt(
                    PromptTemplates.get_executive_summary_prompt(),
                    question=state['question'],
                    sql_query=state['sql_query'],
                    data_summary=data_summary
                )
            
            tools_used.append("LLM Summary Generation")
            
            response = self.llm.invoke(summary_prompt)
            summary = response.content.strip()
            
            duration = time.time() - start_time
            state = update_last_step(
                state, 
                "completed", 
                "Executive summary generated successfully",
                duration,
                tools_used
            )
            
            return update_state(state, executive_summary=summary)
            
        except Exception as e:
            # Provide fallback summary
            fallback_summary = f"Analysis completed for: {state['question']}. Query returned {len(state.get('query_results', []))} rows."
            self.logger.warning(f"Summary generation failed: {e}")
            
            duration = time.time() - start_time
            state = update_last_step(
                state, 
                "failed", 
                f"Summary generation failed: {e}, using fallback",
                duration,
                ["Fallback Summary"]
            )
            
            return update_state(state, executive_summary=fallback_summary)
    
    def _handle_error_node(self, state: AnalystState) -> AnalystState:
        """Node to handle errors gracefully."""
        self.logger.error(f"Workflow error: {state.get('error', 'Unknown error')}")
        return state  # Return state as-is with error
    
    def _check_schema_success(self, state: AnalystState) -> str:
        """Check if schema retrieval was successful."""
        if has_error(state):
            return "error"
        return "continue"
    
    def _check_sql_success(self, state: AnalystState) -> str:
        """Check if SQL generation was successful."""
        if has_error(state):
            return "error"
        return "continue"
    
    def _should_visualize(self, state: AnalystState) -> str:
        """Determine if visualization should be created."""
        if has_error(state):
            return "error"
        
        # Check if we have data to visualize
        results = state.get('query_results', [])
        if not results:
            return "skip"
        
        # Check if the data is suitable for visualization
        df = pd.DataFrame(results)
        if df.empty or len(df.columns) == 0:
            return "skip"
        
        return "visualize"
    
    def _create_data_summary(self, results: List[Dict[str, Any]]) -> str:
        """Create a summary of the query results."""
        try:
            if not results:
                return "No data returned from query."
            
            df = pd.DataFrame(results)
            summary_parts = []
            
            # Basic info
            summary_parts.append(f"Query returned {len(df)} rows and {len(df.columns)} columns.")
            
            # Column information
            numeric_cols = df.select_dtypes(include=['number']).columns
            if len(numeric_cols) > 0:
                summary_parts.append(f"Numeric columns: {', '.join(numeric_cols)}")
                
                # Basic statistics for first numeric column
                first_numeric = numeric_cols[0]
                stats = df[first_numeric].describe()
                summary_parts.append(
                    f"{first_numeric} ranges from {stats['min']:.2f} to {stats['max']:.2f} "
                    f"with mean {stats['mean']:.2f}"
                )
            
            # Categorical information
            cat_cols = df.select_dtypes(include=['object', 'category']).columns
            if len(cat_cols) > 0:
                first_cat = cat_cols[0]
                unique_count = df[first_cat].nunique()
                summary_parts.append(f"{first_cat} has {unique_count} unique values")
            
            return " ".join(summary_parts)
            
        except Exception as e:
            self.logger.warning(f"Data summary creation failed: {e}")
            return f"Query returned {len(results)} rows of data."
    
    def run(self, question: str, table_id: str) -> AnalystState:
        """Run the complete workflow."""
        try:
            self.logger.info(f"Starting workflow for question: {question}")
            
            # Create initial state
            initial_state = AnalystState(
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
            
            # Execute workflow
            final_state = self.graph.invoke(initial_state)
            
            # Store result in conversation memory
            self._store_conversation_turn(final_state)
            
            self.logger.info("Workflow completed successfully")
            return final_state
            
        except Exception as e:
            error_msg = f"Workflow execution failed: {str(e)}"
            self.logger.error(error_msg)
            
            # Create error state
            error_state = AnalystState(
                question=question,
                table_id=table_id,
                schema="",
                sql_query="",
                query_results=[],
                visualization_code="",
                plotly_figure=None,
                executive_summary="",
                error=error_msg,
                process_steps=[]
            )
            
            # Store error in memory too
            self._store_conversation_turn(error_state)
            
            return error_state
    
    def _store_conversation_turn(self, state: AnalystState) -> None:
        """Store the conversation turn in memory."""
        try:
            self.conversation_memory.add_turn(
                question=state.get('question', ''),
                table_id=state.get('table_id', ''),
                sql_query=state.get('sql_query', ''),
                query_results=state.get('query_results', []),
                executive_summary=state.get('executive_summary', ''),
                success=not bool(state.get('error')),
                error=state.get('error')
            )
        except Exception as e:
            self.logger.warning(f"Failed to store conversation turn: {e}")
    
    def get_conversation_memory(self) -> ConversationMemory:
        """Get the conversation memory instance."""
        return self.conversation_memory
    
    def get_context_summary(self) -> str:
        """Get a summary of the conversation context."""
        return self.conversation_memory.get_conversation_summary()
    
    def clear_memory(self) -> None:
        """Clear conversation memory."""
        self.conversation_memory.clear_history()
    
    def get_follow_up_suggestions(self, question: str, table_id: str) -> List[str]:
        """Get follow-up question suggestions based on conversation history."""
        return self.context_retriever.get_follow_up_suggestions(question, table_id)