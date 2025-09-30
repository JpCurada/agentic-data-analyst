import logging
import pandas as pd
from typing import Dict, Any, List
from langchain_google_genai import ChatGoogleGenerativeAI
from ..tools.code_executor import CodeExecutor
from ..prompts.templates import PromptTemplates, format_prompt
from ..constants import (
    GEMINI_MODEL, TEMPERATURE, VISUALIZATION_ERROR, MAX_RETRIES
)


class PlotlyAgent:
    """Agent responsible for generating data visualizations using Plotly."""
    
    def __init__(self, api_key: str):
        """Initialize Plotly Agent."""
        self.code_executor = CodeExecutor()
        self.logger = logging.getLogger(__name__)
        
        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            temperature=TEMPERATURE,
            google_api_key=api_key
        )
        
        self.prompt_template = PromptTemplates.get_plotly_agent_prompt()
    
    def create_visualization(
        self, 
        data: List[Dict[str, Any]], 
        question: str
    ) -> Dict[str, Any]:
        """Create visualization from query results."""
        try:
            # Convert data to DataFrame
            df = pd.DataFrame(data)
            
            if df.empty:
                return {
                    'figure': None,
                    'code': '',
                    'success': False,
                    'error': 'No data to visualize'
                }
            
            # Generate data preview for prompt
            data_preview = self._generate_data_preview(df)
            
            # Generate visualization code
            code_result = self._generate_visualization_code(question, data_preview)
            
            if not code_result['success']:
                # Try fallback visualization
                self.logger.info("Attempting fallback visualization")
                return self.code_executor.create_fallback_visualization(df)
            
            # Execute the generated code
            execution_result = self.code_executor.execute_visualization_code(
                code_result['code'], df
            )
            
            if not execution_result['success']:
                # Try fallback visualization
                self.logger.info("Code execution failed, attempting fallback")
                return self.code_executor.create_fallback_visualization(df)
            
            return execution_result
            
        except Exception as e:
            error_msg = f"{VISUALIZATION_ERROR}: {str(e)}"
            self.logger.error(error_msg)
            
            # Try fallback as last resort
            try:
                df = pd.DataFrame(data)
                return self.code_executor.create_fallback_visualization(df)
            except:
                return {
                    'figure': None,
                    'code': '',
                    'success': False,
                    'error': error_msg
                }
    
    def _generate_data_preview(self, df: pd.DataFrame) -> str:
        """Generate data preview for the prompt."""
        preview = []
        
        # Basic info
        preview.append(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
        preview.append("")
        
        # Column information
        preview.append("Columns and types:")
        for col in df.columns:
            dtype = str(df[col].dtype)
            non_null = df[col].count()
            preview.append(f"- {col}: {dtype} ({non_null} non-null)")
        preview.append("")
        
        # Sample data (first 5 rows)
        preview.append("Sample data:")
        sample_df = df.head(5)
        
        # Format as simple table
        headers = list(sample_df.columns)
        preview.append(" | ".join(headers))
        preview.append(" | ".join(["-" * len(h) for h in headers]))
        
        for _, row in sample_df.iterrows():
            row_values = []
            for col in headers:
                value = str(row[col])
                if len(value) > 20:
                    value = value[:17] + "..."
                row_values.append(value)
            preview.append(" | ".join(row_values))
        
        return "\n".join(preview)
    
    def _generate_visualization_code(
        self, 
        question: str, 
        data_preview: str
    ) -> Dict[str, Any]:
        """Generate Plotly visualization code."""
        try:
            # Format the prompt
            prompt = format_prompt(
                self.prompt_template,
                question=question,
                data_preview=data_preview
            )
            
            # Generate code with retries
            for attempt in range(MAX_RETRIES + 1):
                try:
                    # Get response from LLM
                    response = self.llm.invoke(prompt)
                    
                    # Extract code from response
                    code = self._extract_code(response.content)
                    
                    # Basic validation
                    if 'fig' not in code:
                        raise Exception("Generated code must assign a figure to variable 'fig'")
                    
                    self.logger.info(f"Visualization code generated successfully on attempt {attempt + 1}")
                    
                    return {
                        'code': code,
                        'success': True,
                        'error': None,
                        'attempt': attempt + 1
                    }
                    
                except Exception as e:
                    if attempt < MAX_RETRIES:
                        self.logger.warning(f"Code generation attempt {attempt + 1} failed: {e}")
                        # Add error context for retry
                        prompt += f"\n\nPrevious attempt failed with error: {e}\nPlease generate corrected code."
                    else:
                        raise e
            
        except Exception as e:
            error_msg = f"Code generation failed: {str(e)}"
            self.logger.error(error_msg)
            
            return {
                'code': '',
                'success': False,
                'error': error_msg,
                'attempt': MAX_RETRIES + 1
            }
    
    def _extract_code(self, response: str) -> str:
        """Extract Python code from LLM response."""
        # Clean up the response
        code = response.strip()
        
        # Remove any markdown code blocks
        if code.startswith('```python'):
            code = code[9:]
        elif code.startswith('```'):
            code = code[3:]
        
        if code.endswith('```'):
            code = code[:-3]
        
        # Remove any "CODE:" prefix
        if code.upper().startswith('CODE:'):
            code = code[5:]
        
        # Clean up whitespace
        code = code.strip()
        
        return code
    
    def suggest_chart_type(
        self, 
        data: List[Dict[str, Any]], 
        question: str
    ) -> str:
        """Suggest appropriate chart type based on data and question."""
        try:
            df = pd.DataFrame(data)
            
            # Get data characteristics
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            datetime_cols = df.select_dtypes(include=['datetime']).columns.tolist()
            
            # Prepare context for chart type selection
            columns_info = {
                'numeric': numeric_cols,
                'categorical': categorical_cols,
                'datetime': datetime_cols
            }
            
            sample_data = df.head(3).to_dict('records')
            
            chart_prompt = format_prompt(
                PromptTemplates.get_chart_type_selection_prompt(),
                columns=str(columns_info),
                data_types=str(df.dtypes.to_dict()),
                sample_data=str(sample_data),
                question=question
            )
            
            response = self.llm.invoke(chart_prompt)
            chart_type = response.content.strip().lower()
            
            # Validate chart type
            valid_types = ['bar', 'line', 'scatter', 'pie', 'histogram', 'box', 'heatmap']
            for chart in valid_types:
                if chart in chart_type:
                    return chart
            
            # Default fallback
            return 'bar'
            
        except Exception as e:
            self.logger.warning(f"Chart type suggestion failed: {e}")
            return 'bar'  # Safe default
    
    def enhance_visualization(
        self, 
        figure, 
        question: str
    ) -> Any:
        """Enhance visualization with better styling and formatting."""
        try:
            # Update layout for better appearance
            figure.update_layout(
                title=dict(
                    text=f"Analysis: {question}",
                    x=0.5,
                    font=dict(size=16)
                ),
                font=dict(size=12),
                plot_bgcolor='white',
                paper_bgcolor='white',
                showlegend=True,
                margin=dict(l=50, r=50, t=80, b=50)
            )
            
            # Update grid styling
            figure.update_xaxes(
                showgrid=True,
                gridwidth=1,
                gridcolor='lightgray'
            )
            figure.update_yaxes(
                showgrid=True,
                gridwidth=1,
                gridcolor='lightgray'
            )
            
            return figure
            
        except Exception as e:
            self.logger.warning(f"Figure enhancement failed: {e}")
            return figure  # Return original if enhancement fails