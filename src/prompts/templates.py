from typing import Dict, Any


class PromptTemplates:
    """Collection of prompt templates for different agents."""
    
    @staticmethod
    def get_sql_agent_prompt() -> str:
        """Get prompt template for SQL agent."""
        return """You are a BigQuery SQL expert. Convert natural language questions to valid SQL.

CONTEXT:
Table: {table_id}
Schema: {schema}

QUESTION: {question}

RULES:
1. Generate ONLY valid BigQuery Standard SQL
2. Use exact column names from schema
3. Include appropriate aggregations for analytical questions
4. Add ORDER BY and LIMIT clauses when relevant
5. Return ONLY the SQL query, no explanations
6. Use backticks around table names if they contain dots or special characters
7. Handle DATE and TIMESTAMP functions appropriately for BigQuery
8. Use SAFE functions when dealing with potential divisions by zero

SQL:"""
    
    @staticmethod
    def get_sql_agent_with_context_prompt() -> str:
        """Get context-aware prompt template for SQL agent."""
        return """You are a BigQuery SQL expert. Convert natural language questions to valid SQL using conversation context.

CONVERSATION CONTEXT:
{context}

CURRENT REQUEST:
Table: {table_id}
Schema: {schema}
Question: {question}

RULES:
1. Generate ONLY valid BigQuery Standard SQL
2. Use exact column names from schema
3. Include appropriate aggregations for analytical questions
4. Add ORDER BY and LIMIT clauses when relevant
5. Return ONLY the SQL query, no explanations
6. Use backticks around table names if they contain dots or special characters
7. Handle DATE and TIMESTAMP functions appropriately for BigQuery
8. Use SAFE functions when dealing with potential divisions by zero
9. Consider the conversation context to provide more relevant and informed queries
10. Build upon previous successful approaches when applicable
11. Use similar patterns from successful queries in the context

SQL:"""
    
    @staticmethod
    def get_plotly_agent_prompt() -> str:
        """Get prompt template for Plotly agent."""
        return """You are a data visualization expert. Generate Plotly code to visualize data.

DATA STRUCTURE:
{data_preview}

USER QUESTION: {question}

REQUIREMENTS:
1. Analyze the data structure and question intent
2. Choose the most appropriate chart type (bar, line, scatter, pie, etc.)
3. Generate clean, executable Python code using Plotly
4. Include proper labels, titles, and formatting
5. Store the figure in a variable called 'fig'
6. Return ONLY executable Python code
7. Use the variable 'data' which contains the query results as a pandas DataFrame
8. Make the visualization clear and informative
9. Add appropriate colors and styling

AVAILABLE: pandas as pd, plotly.graph_objects as go, plotly.express as px
The data is available as 'data' variable (pandas DataFrame).

CODE:"""
    
    @staticmethod
    def get_executive_summary_prompt() -> str:
        """Get prompt template for executive summary generation."""
        return """Generate a concise executive summary of this data analysis.

QUESTION: {question}
SQL QUERY: {sql_query}
DATA INSIGHTS: {data_summary}

Provide:
1. Key finding (1-2 sentences)
2. Notable trends or patterns
3. Actionable insight

Keep it under 100 words, executive-level language.

SUMMARY:"""
    
    @staticmethod
    def get_context_aware_summary_prompt() -> str:
        """Get context-aware prompt template for executive summary generation."""
        return """Generate a comprehensive executive summary considering conversation history.

CONVERSATION CONTEXT:
{context}

CURRENT ANALYSIS:
Question: {question}
SQL Query: {sql_query}
Data Insights: {data_summary}

Provide:
1. Key finding in the context of previous analyses
2. Notable trends or patterns compared to prior queries
3. How this analysis builds on or differs from previous insights
4. Actionable insight

Keep it under 150 words, executive-level language that acknowledges the broader conversation.

SUMMARY:"""
    
    @staticmethod
    def get_chart_type_selection_prompt() -> str:
        """Get prompt for chart type selection based on data."""
        return """Based on the data structure and user question, recommend the most appropriate chart type.

DATA COLUMNS: {columns}
DATA TYPES: {data_types}
SAMPLE DATA: {sample_data}
USER QUESTION: {question}

Consider:
- Number of variables (categorical vs numeric)
- Data distribution 
- Time series patterns
- Comparison needs
- Correlation analysis

Recommend ONE of these chart types:
- bar: For categorical comparisons
- line: For time series or trends
- scatter: For correlation between two numeric variables
- pie: For parts of a whole (with few categories)
- histogram: For distribution of single numeric variable
- box: For distribution comparison across categories
- heatmap: For correlation matrices or pivot tables

CHART_TYPE:"""
    
    @staticmethod
    def get_data_summary_prompt() -> str:
        """Get prompt for generating data summary."""
        return """Analyze this dataset and provide key insights.

DATA PREVIEW:
{data_preview}

QUESTION CONTEXT: {question}

Provide:
1. Data shape and key columns
2. Notable patterns or trends
3. Statistical highlights (if applicable)
4. Data quality observations

Keep it concise and factual.

ANALYSIS:"""


def format_prompt(template: str, **kwargs) -> str:
    """Format a prompt template with provided arguments."""
    try:
        return template.format(**kwargs)
    except KeyError as e:
        raise ValueError(f"Missing required template parameter: {e}")


def get_prompt_by_name(prompt_name: str) -> str:
    """Get prompt template by name."""
    prompt_map = {
        'sql_agent': PromptTemplates.get_sql_agent_prompt(),
        'sql_agent_with_context': PromptTemplates.get_sql_agent_with_context_prompt(),
        'plotly_agent': PromptTemplates.get_plotly_agent_prompt(),
        'executive_summary': PromptTemplates.get_executive_summary_prompt(),
        'context_aware_summary': PromptTemplates.get_context_aware_summary_prompt(),
        'chart_type_selection': PromptTemplates.get_chart_type_selection_prompt(),
        'data_summary': PromptTemplates.get_data_summary_prompt(),
    }
    
    if prompt_name not in prompt_map:
        raise ValueError(f"Unknown prompt name: {prompt_name}")
    
    return prompt_map[prompt_name]