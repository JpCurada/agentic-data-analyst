import logging
from typing import Dict, Any, Optional
from langchain.llms import BaseLLM
from langchain_google_genai import ChatGoogleGenerativeAI
from ..tools.bigquery_tool import BigQueryTool
from ..prompts.templates import PromptTemplates, format_prompt
from ..constants import (
    GEMINI_MODEL, TEMPERATURE, SQL_GENERATION_ERROR, MAX_RETRIES
)


class SQLAgent:
    """Agent responsible for generating SQL queries from natural language."""
    
    def __init__(self, bigquery_tool: BigQueryTool, api_key: str, context_retriever=None):
        """Initialize SQL Agent."""
        self.bigquery_tool = bigquery_tool
        self.context_retriever = context_retriever
        self.logger = logging.getLogger(__name__)
        
        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            temperature=TEMPERATURE,
            google_api_key=api_key
        )
        
        self.prompt_template = PromptTemplates.get_sql_agent_prompt()
        self.context_aware_template = PromptTemplates.get_sql_agent_with_context_prompt()
    
    def generate_sql(
        self, 
        question: str, 
        table_id: str, 
        schema: str
    ) -> Dict[str, Any]:
        """Generate SQL query from natural language question."""
        try:
            # Get conversation context if available
            context = ""
            if self.context_retriever:
                context = self.context_retriever.get_context_for_prompt(question, table_id)
            
            # Choose template based on context availability
            if context:
                template = self.context_aware_template
                prompt = format_prompt(
                    template,
                    question=question,
                    table_id=table_id,
                    schema=schema,
                    context=context
                )
                self.logger.info("Using context-aware SQL generation")
            else:
                template = self.prompt_template
                prompt = format_prompt(
                    template,
                    question=question,
                    table_id=table_id,
                    schema=schema
                )
                self.logger.info("Using standard SQL generation")
            
            # Generate SQL with retries
            for attempt in range(MAX_RETRIES + 1):
                try:
                    # Get response from LLM
                    response = self.llm.invoke(prompt)
                    
                    # Extract SQL from response
                    sql_query = self._extract_sql(response.content)
                    
                    # Validate the query
                    self.bigquery_tool.validate_query(sql_query)
                    self.bigquery_tool.dry_run_query(sql_query)
                    
                    self.logger.info(f"SQL generated successfully on attempt {attempt + 1}")
                    
                    return {
                        'sql_query': sql_query,
                        'success': True,
                        'error': None,
                        'attempt': attempt + 1
                    }
                    
                except Exception as e:
                    if attempt < MAX_RETRIES:
                        self.logger.warning(f"SQL generation attempt {attempt + 1} failed: {e}")
                        # Add error context for retry
                        prompt += f"\n\nPrevious attempt failed with error: {e}\nPlease generate a corrected SQL query."
                    else:
                        raise e
            
        except Exception as e:
            error_msg = f"{SQL_GENERATION_ERROR}: {str(e)}"
            self.logger.error(error_msg)
            
            return {
                'sql_query': '',
                'success': False,
                'error': error_msg,
                'attempt': MAX_RETRIES + 1
            }
    
    def _extract_sql(self, response: str) -> str:
        """Extract SQL query from LLM response."""
        # Clean up the response
        sql = response.strip()
        
        # Remove any markdown code blocks
        if sql.startswith('```sql'):
            sql = sql[6:]
        elif sql.startswith('```'):
            sql = sql[3:]
        
        if sql.endswith('```'):
            sql = sql[:-3]
        
        # Remove any "SQL:" prefix
        if sql.upper().startswith('SQL:'):
            sql = sql[4:]
        
        # Clean up whitespace
        sql = sql.strip()
        
        # Ensure it ends with semicolon (optional for BigQuery but good practice)
        if not sql.endswith(';'):
            sql += ';'
        
        return sql
    
    def get_schema_with_sample(self, table_id: str) -> str:
        """Get table schema with sample data for better context."""
        try:
            # Get basic schema
            schema = self.bigquery_tool.get_table_schema(table_id)
            
            # Get sample data
            sample_data = self.bigquery_tool.get_table_preview(table_id, limit=3)
            
            # Combine schema with sample
            enhanced_schema = f"SCHEMA:\n{schema}\n\nSAMPLE DATA:\n"
            
            if sample_data:
                # Add column headers
                headers = list(sample_data[0].keys())
                enhanced_schema += " | ".join(headers) + "\n"
                enhanced_schema += " | ".join(["-" * len(h) for h in headers]) + "\n"
                
                # Add sample rows
                for row in sample_data:
                    row_values = [str(row.get(h, '')) for h in headers]
                    enhanced_schema += " | ".join(row_values) + "\n"
            
            return enhanced_schema
            
        except Exception as e:
            self.logger.warning(f"Could not get enhanced schema: {e}")
            # Fallback to basic schema
            return self.bigquery_tool.get_table_schema(table_id)
    
    def improve_query_with_context(
        self, 
        original_query: str, 
        error_message: str, 
        question: str, 
        table_id: str, 
        schema: str
    ) -> str:
        """Improve SQL query based on error feedback."""
        improvement_prompt = f"""
The following SQL query failed with an error. Please fix it.

ORIGINAL QUESTION: {question}
TABLE: {table_id}
SCHEMA: {schema}

FAILED QUERY:
{original_query}

ERROR:
{error_message}

Please generate a corrected SQL query that addresses the error while answering the original question.

CORRECTED SQL:
"""
        
        try:
            response = self.llm.invoke(improvement_prompt)
            return self._extract_sql(response.content)
        except Exception as e:
            self.logger.error(f"Query improvement failed: {e}")
            raise Exception(f"Could not improve query: {e}")