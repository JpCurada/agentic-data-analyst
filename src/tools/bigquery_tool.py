from typing import List, Dict, Any, Optional
import logging
from google.cloud import bigquery
from google.cloud.exceptions import GoogleCloudError
from ..constants import (
    QUERY_TIMEOUT, MAX_ROWS_DISPLAY, FORBIDDEN_OPERATIONS,
    QUERY_EXECUTION_ERROR, INVALID_QUERY_ERROR
)


class BigQueryTool:
    """Tool for executing BigQuery operations."""
    
    def __init__(self, project_id: str):
        """Initialize BigQuery client."""
        self.project_id = project_id
        self.client = bigquery.Client(project=project_id)
        self.logger = logging.getLogger(__name__)
    
    def get_table_schema(self, table_id: str) -> str:
        """Get schema information for a BigQuery table."""
        try:
            table_ref = self.client.get_table(table_id)
            schema_info = []
            
            for field in table_ref.schema:
                field_info = f"{field.name}: {field.field_type}"
                if field.mode != "NULLABLE":
                    field_info += f" ({field.mode})"
                if field.description:
                    field_info += f" - {field.description}"
                schema_info.append(field_info)
            
            return "\n".join(schema_info)
            
        except GoogleCloudError as e:
            self.logger.error(f"Failed to get schema for {table_id}: {e}")
            raise Exception(f"Failed to retrieve table schema: {e}")
    
    def validate_query(self, query: str) -> bool:
        """Validate SQL query for safety."""
        query_upper = query.upper()
        
        for operation in FORBIDDEN_OPERATIONS:
            if operation in query_upper:
                raise Exception(f"{INVALID_QUERY_ERROR}: {operation}")
        
        return True
    
    def dry_run_query(self, query: str) -> bool:
        """Perform dry run to validate query without execution."""
        try:
            job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
            self.client.query(query, job_config=job_config)
            return True
        except GoogleCloudError as e:
            self.logger.error(f"Dry run failed for query: {e}")
            raise Exception(f"Query validation failed: {e}")
    
    def execute_query(self, query: str) -> List[Dict[str, Any]]:
        """Execute SQL query and return results."""
        try:
            # Validate query first
            self.validate_query(query)
            self.dry_run_query(query)
            
            # Configure job
            job_config = bigquery.QueryJobConfig(
                maximum_bytes_billed=1000000000,  # 1GB limit
                use_query_cache=True
            )
            
            # Execute query
            query_job = self.client.query(query, job_config=job_config)
            
            # Wait for completion with timeout
            results = query_job.result(timeout=QUERY_TIMEOUT)
            
            # Convert to list of dictionaries
            rows = []
            for row in results:
                row_dict = {}
                for key, value in row.items():
                    # Handle BigQuery specific types
                    if hasattr(value, 'isoformat'):  # datetime objects
                        row_dict[key] = value.isoformat()
                    elif isinstance(value, (list, dict)):
                        row_dict[key] = str(value)  # Convert complex types to string
                    else:
                        row_dict[key] = value
                rows.append(row_dict)
                
                # Limit rows for display
                if len(rows) >= MAX_ROWS_DISPLAY:
                    break
            
            self.logger.info(f"Query executed successfully, returned {len(rows)} rows")
            return rows
            
        except GoogleCloudError as e:
            self.logger.error(f"BigQuery execution failed: {e}")
            raise Exception(f"{QUERY_EXECUTION_ERROR}: {e}")
        except Exception as e:
            self.logger.error(f"Query execution error: {e}")
            raise
    
    def get_dataset_tables(self, dataset_id: str) -> List[str]:
        """Get list of tables in a dataset."""
        try:
            dataset_ref = bigquery.DatasetReference(self.project_id, dataset_id)
            tables = self.client.list_tables(dataset_ref)
            return [table.table_id for table in tables]
        except GoogleCloudError as e:
            self.logger.error(f"Failed to list tables in {dataset_id}: {e}")
            raise Exception(f"Failed to retrieve dataset tables: {e}")
    
    def get_table_preview(self, table_id: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Get preview of table data."""
        preview_query = f"SELECT * FROM `{table_id}` LIMIT {limit}"
        return self.execute_query(preview_query)