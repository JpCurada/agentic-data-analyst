import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime
import json


class ResponseFormatter:
    """Formatter for various response types and data structures."""
    
    @staticmethod
    def format_query_results(results: List[Dict[str, Any]]) -> str:
        """Format query results for display."""
        if not results:
            return "No data returned from query."
        
        try:
            df = pd.DataFrame(results)
            
            # Create formatted output
            output = []
            output.append(f"Query Results ({len(df)} rows, {len(df.columns)} columns)")
            output.append("=" * 50)
            
            # Show column info
            output.append("Columns:")
            for col in df.columns:
                dtype = str(df[col].dtype)
                non_null = df[col].count()
                output.append(f"  {col}: {dtype} ({non_null} non-null)")
            
            output.append("")
            
            # Show sample data
            output.append("Sample data:")
            output.append(df.head().to_string())
            
            return "\n".join(output)
            
        except Exception as e:
            return f"Error formatting results: {e}"
    
    @staticmethod
    def format_sql_query(query: str) -> str:
        """Format SQL query with proper indentation."""
        if not query:
            return ""
        
        try:
            # Basic SQL formatting
            keywords = [
                'SELECT', 'FROM', 'WHERE', 'GROUP BY', 'ORDER BY', 
                'HAVING', 'JOIN', 'LEFT JOIN', 'RIGHT JOIN', 'INNER JOIN',
                'UNION', 'CASE', 'WHEN', 'THEN', 'ELSE', 'END'
            ]
            
            formatted = query
            
            # Add line breaks before major keywords
            for keyword in keywords:
                formatted = formatted.replace(f' {keyword} ', f'\n{keyword} ')
                formatted = formatted.replace(f' {keyword.lower()} ', f'\n{keyword} ')
            
            # Clean up multiple newlines
            lines = [line.strip() for line in formatted.split('\n') if line.strip()]
            
            return '\n'.join(lines)
            
        except Exception:
            return query  # Return original if formatting fails
    
    @staticmethod
    def format_error_message(error: str, context: Optional[str] = None) -> str:
        """Format error messages consistently."""
        if not error:
            return "Unknown error occurred"
        
        formatted = f"❌ {error}"
        
        if context:
            formatted += f"\n\nContext: {context}"
        
        return formatted
    
    @staticmethod
    def format_success_message(message: str, details: Optional[str] = None) -> str:
        """Format success messages consistently."""
        formatted = f"✅ {message}"
        
        if details:
            formatted += f"\n\n{details}"
        
        return formatted
    
    @staticmethod
    def format_data_summary(data: List[Dict[str, Any]]) -> str:
        """Create a formatted summary of the data."""
        if not data:
            return "No data available"
        
        try:
            df = pd.DataFrame(data)
            summary = []
            
            # Basic info
            summary.append(f"📊 Data Summary")
            summary.append(f"Rows: {len(df)}")
            summary.append(f"Columns: {len(df.columns)}")
            summary.append("")
            
            # Column analysis
            numeric_cols = df.select_dtypes(include=['number']).columns
            text_cols = df.select_dtypes(include=['object']).columns
            date_cols = df.select_dtypes(include=['datetime']).columns
            
            if len(numeric_cols) > 0:
                summary.append(f"📈 Numeric columns ({len(numeric_cols)}):")
                for col in numeric_cols:
                    stats = df[col].describe()
                    summary.append(f"  {col}: min={stats['min']:.2f}, max={stats['max']:.2f}, mean={stats['mean']:.2f}")
                summary.append("")
            
            if len(text_cols) > 0:
                summary.append(f"📝 Text columns ({len(text_cols)}):")
                for col in text_cols:
                    unique_count = df[col].nunique()
                    summary.append(f"  {col}: {unique_count} unique values")
                summary.append("")
            
            if len(date_cols) > 0:
                summary.append(f"📅 Date columns ({len(date_cols)}):")
                for col in date_cols:
                    min_date = df[col].min()
                    max_date = df[col].max()
                    summary.append(f"  {col}: {min_date} to {max_date}")
            
            return "\n".join(summary)
            
        except Exception as e:
            return f"Error creating data summary: {e}"
    
    @staticmethod
    def format_workflow_status(state: Dict[str, Any]) -> str:
        """Format workflow execution status."""
        status_parts = []
        
        # Check each step
        steps = [
            ("Schema Retrieved", bool(state.get('schema'))),
            ("SQL Generated", bool(state.get('sql_query'))),
            ("Query Executed", bool(state.get('query_results'))),
            ("Visualization Created", bool(state.get('plotly_figure'))),
            ("Summary Generated", bool(state.get('executive_summary')))
        ]
        
        status_parts.append("🔄 Workflow Status:")
        
        for step_name, completed in steps:
            icon = "✅" if completed else "⏳"
            status_parts.append(f"  {icon} {step_name}")
        
        # Add error if present
        if state.get('error'):
            status_parts.append(f"\n❌ Error: {state['error']}")
        
        return "\n".join(status_parts)
    
    @staticmethod
    def format_table_schema(schema_text: str) -> str:
        """Format table schema for better readability."""
        if not schema_text:
            return "No schema information available"
        
        try:
            lines = schema_text.split('\n')
            formatted = []
            
            formatted.append("📋 Table Schema:")
            formatted.append("=" * 40)
            
            for line in lines:
                if line.strip():
                    # Add indentation for better readability
                    if ':' in line:
                        parts = line.split(':', 1)
                        field_name = parts[0].strip()
                        field_info = parts[1].strip()
                        formatted.append(f"  📌 {field_name}")
                        formatted.append(f"     Type: {field_info}")
                    else:
                        formatted.append(f"  {line.strip()}")
            
            return "\n".join(formatted)
            
        except Exception:
            return schema_text  # Return original if formatting fails
    
    @staticmethod
    def format_json_response(data: Dict[str, Any]) -> str:
        """Format JSON response for API endpoints."""
        try:
            return json.dumps(data, indent=2, default=str)
        except Exception as e:
            return f"Error formatting JSON: {e}"
    
    @staticmethod
    def truncate_text(text: str, max_length: int = 100) -> str:
        """Truncate text to specified length with ellipsis."""
        if not text or len(text) <= max_length:
            return text
        
        return text[:max_length-3] + "..."
    
    @staticmethod
    def format_execution_time(start_time: datetime, end_time: datetime) -> str:
        """Format execution time duration."""
        try:
            duration = end_time - start_time
            total_seconds = duration.total_seconds()
            
            if total_seconds < 1:
                return f"{total_seconds*1000:.0f}ms"
            elif total_seconds < 60:
                return f"{total_seconds:.1f}s"
            else:
                minutes = int(total_seconds // 60)
                seconds = total_seconds % 60
                return f"{minutes}m {seconds:.1f}s"
                
        except Exception:
            return "Unknown duration"