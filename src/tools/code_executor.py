import sys
import io
import logging
import traceback
from typing import Dict, Any, Optional
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from ..constants import VISUALIZATION_ERROR


class CodeExecutor:
    """Safe Python code execution for visualization generation."""
    
    def __init__(self):
        """Initialize code executor."""
        self.logger = logging.getLogger(__name__)
        
        # Define safe globals for code execution
        self.safe_globals = {
            '__builtins__': {
                'len': len,
                'str': str,
                'int': int,
                'float': float,
                'list': list,
                'dict': dict,
                'tuple': tuple,
                'set': set,
                'range': range,
                'enumerate': enumerate,
                'zip': zip,
                'max': max,
                'min': min,
                'sum': sum,
                'abs': abs,
                'round': round,
                'sorted': sorted,
                'reversed': reversed,
                'isinstance': isinstance,
                'hasattr': hasattr,
                'getattr': getattr,
                'type': type,
            },
            'pd': pd,
            'go': go,
            'px': px,
        }
    
    def validate_code(self, code: str) -> bool:
        """Validate code for dangerous operations."""
        dangerous_patterns = [
            'import os',
            'import sys',
            'import subprocess',
            'import shutil',
            'import socket',
            'import urllib',
            'import requests',
            'open(',
            'file(',
            'exec(',
            'eval(',
            '__import__',
            'compile(',
            'globals(',
            'locals(',
            'vars(',
            'dir(',
            'getattr(',
            'setattr(',
            'delattr(',
            'hasattr(',
        ]
        
        code_lower = code.lower()
        for pattern in dangerous_patterns:
            if pattern in code_lower:
                raise Exception(f"Dangerous operation detected: {pattern}")
        
        return True
    
    def execute_visualization_code(
        self, 
        code: str, 
        data: pd.DataFrame
    ) -> Dict[str, Any]:
        """Execute visualization code safely and return results."""
        try:
            # Validate code first
            self.validate_code(code)
            
            # Prepare execution environment
            local_vars = {
                'data': data,
                'df': data,  # Common alias
                'fig': None,
            }
            
            # Capture stdout/stderr
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            stdout_capture = io.StringIO()
            stderr_capture = io.StringIO()
            
            try:
                sys.stdout = stdout_capture
                sys.stderr = stderr_capture
                
                # Execute the code
                exec(code, self.safe_globals, local_vars)
                
                # Get the figure
                fig = local_vars.get('fig')
                if fig is None:
                    raise Exception("Code must assign a Plotly figure to variable 'fig'")
                
                # Get output
                stdout_output = stdout_capture.getvalue()
                stderr_output = stderr_capture.getvalue()
                
                result = {
                    'figure': fig,
                    'code': code,
                    'stdout': stdout_output,
                    'stderr': stderr_output,
                    'success': True,
                    'error': None
                }
                
                self.logger.info("Visualization code executed successfully")
                return result
                
            finally:
                # Restore stdout/stderr
                sys.stdout = old_stdout
                sys.stderr = old_stderr
                
        except Exception as e:
            error_msg = f"{VISUALIZATION_ERROR}: {str(e)}"
            self.logger.error(f"Code execution failed: {e}")
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            return {
                'figure': None,
                'code': code,
                'stdout': '',
                'stderr': str(e),
                'success': False,
                'error': error_msg
            }
    
    def create_fallback_visualization(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Create a simple fallback visualization when code execution fails."""
        try:
            # Simple bar chart of first numeric column
            numeric_cols = data.select_dtypes(include=['number']).columns
            
            if len(numeric_cols) > 0:
                col = numeric_cols[0]
                
                # If there's a categorical column, use it for x-axis
                cat_cols = data.select_dtypes(include=['object', 'category']).columns
                if len(cat_cols) > 0:
                    x_col = cat_cols[0]
                    # Group by categorical and sum numeric
                    grouped = data.groupby(x_col)[col].sum().reset_index()
                    fig = px.bar(grouped, x=x_col, y=col, 
                               title=f"Fallback Visualization: {col} by {x_col}")
                else:
                    # Just show distribution
                    fig = px.histogram(data, x=col, 
                                     title=f"Fallback Visualization: Distribution of {col}")
            else:
                # No numeric columns, show count of first categorical
                cat_cols = data.select_dtypes(include=['object', 'category']).columns
                if len(cat_cols) > 0:
                    col = cat_cols[0]
                    counts = data[col].value_counts().reset_index()
                    counts.columns = [col, 'count']
                    fig = px.bar(counts, x=col, y='count',
                               title=f"Fallback Visualization: Count of {col}")
                else:
                    # Show data table as last resort
                    fig = go.Figure(data=[go.Table(
                        header=dict(values=list(data.columns)),
                        cells=dict(values=[data[col] for col in data.columns])
                    )])
                    fig.update_layout(title="Data Table View")
            
            return {
                'figure': fig,
                'code': 'Fallback visualization',
                'stdout': '',
                'stderr': '',
                'success': True,
                'error': None
            }
            
        except Exception as e:
            self.logger.error(f"Fallback visualization failed: {e}")
            return {
                'figure': None,
                'code': 'Fallback failed',
                'stdout': '',
                'stderr': str(e),
                'success': False,
                'error': f"Fallback visualization failed: {e}"
            }