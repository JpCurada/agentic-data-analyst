# Model configuration
GEMINI_MODEL = "gemini-2.0-flash-exp"
TEMPERATURE = 0

# Query limits
MAX_RETRIES = 2
MAX_ROWS_DISPLAY = 100
QUERY_TIMEOUT = 300

# Visualization defaults
DEFAULT_CHART_HEIGHT = 500
DEFAULT_CHART_WIDTH = 800
COLOR_SCHEME = "plotly"

# Dangerous SQL operations
FORBIDDEN_OPERATIONS = ["DROP", "DELETE", "TRUNCATE", "ALTER", "INSERT", "UPDATE"]

# Streamlit config
PAGE_TITLE = "Agentic Data Analyst"
PAGE_ICON = "📊"

# BigQuery configuration
PROJECT_ID = None  # Will be set from environment or user input
DATASET_ID = None  # Will be set from user selection

# Agent configuration
SQL_AGENT_NAME = "sql_agent"
PLOTLY_AGENT_NAME = "plotly_agent"
SUPERVISOR_AGENT_NAME = "supervisor"

# Tool names
BIGQUERY_TOOL_NAME = "bigquery_tool"
CODE_EXECUTOR_TOOL_NAME = "code_executor"

# Error messages
SQL_GENERATION_ERROR = "Failed to generate SQL query"
QUERY_EXECUTION_ERROR = "Failed to execute query on BigQuery"
VISUALIZATION_ERROR = "Failed to generate visualization"
INVALID_QUERY_ERROR = "Query contains forbidden operations"

# Success messages
QUERY_SUCCESS = "Query executed successfully"
VISUALIZATION_SUCCESS = "Visualization created successfully"

# Prompt template keys
SQL_PROMPT_TEMPLATE = "sql_agent_prompt"
PLOTLY_PROMPT_TEMPLATE = "plotly_agent_prompt"
SUMMARY_PROMPT_TEMPLATE = "summary_prompt"

# State keys
STATE_QUESTION = "question"
STATE_TABLE_ID = "table_id"
STATE_SCHEMA = "schema"
STATE_SQL_QUERY = "sql_query"
STATE_QUERY_RESULTS = "query_results"
STATE_VISUALIZATION_CODE = "visualization_code"
STATE_PLOTLY_FIGURE = "plotly_figure"
STATE_EXECUTIVE_SUMMARY = "executive_summary"
STATE_ERROR = "error"

# File extensions
ALLOWED_EXPORT_FORMATS = [".png", ".html", ".pdf", ".svg"]

# Cache settings
SCHEMA_CACHE_TTL = 3600  # 1 hour in seconds
QUERY_CACHE_TTL = 1800   # 30 minutes in seconds