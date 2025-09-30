import re
from typing import Tuple, List, Optional
from ..constants import FORBIDDEN_OPERATIONS


class InputValidator:
    """Validator for user inputs and system parameters."""
    
    @staticmethod
    def validate_table_id(table_id: str) -> Tuple[bool, str]:
        """Validate BigQuery table ID format."""
        if not table_id:
            return False, "Table ID cannot be empty"
        
        # Check format: project.dataset.table
        parts = table_id.split('.')
        if len(parts) != 3:
            return False, "Table ID must be in format: project.dataset.table"
        
        project, dataset, table = parts
        
        # Validate each part
        for part, name in [(project, "project"), (dataset, "dataset"), (table, "table")]:
            if not part:
                return False, f"{name} cannot be empty"
            
            # Check for valid characters (alphanumeric, hyphens, underscores)
            if not re.match(r'^[a-zA-Z0-9_-]+$', part):
                return False, f"{name} contains invalid characters"
        
        return True, ""
    
    @staticmethod
    def validate_question(question: str) -> Tuple[bool, str]:
        """Validate user question."""
        if not question or not question.strip():
            return False, "Question cannot be empty"
        
        # Check minimum length
        if len(question.strip()) < 3:
            return False, "Question too short (minimum 3 characters)"
        
        # Check maximum length
        if len(question) > 1000:
            return False, "Question too long (maximum 1000 characters)"
        
        # Check for potentially dangerous content
        dangerous_patterns = [
            r'exec\s*\(',
            r'eval\s*\(',
            r'import\s+os',
            r'import\s+sys',
            r'__import__',
            r'subprocess',
        ]
        
        question_lower = question.lower()
        for pattern in dangerous_patterns:
            if re.search(pattern, question_lower):
                return False, "Question contains potentially unsafe content"
        
        return True, ""
    
    @staticmethod
    def validate_sql_query(query: str) -> Tuple[bool, str]:
        """Validate SQL query for safety."""
        if not query or not query.strip():
            return False, "SQL query cannot be empty"
        
        query_upper = query.upper().strip()
        
        # Check for forbidden operations
        for operation in FORBIDDEN_OPERATIONS:
            if operation in query_upper:
                return False, f"Forbidden SQL operation: {operation}"
        
        # Must be a SELECT statement
        if not query_upper.startswith('SELECT'):
            return False, "Only SELECT statements are allowed"
        
        # Check for potentially dangerous patterns
        dangerous_patterns = [
            r';\s*SELECT',  # Multiple statements
            r';\s*INSERT',
            r';\s*UPDATE',
            r';\s*DELETE',
            r';\s*CREATE',
            r';\s*DROP',
            r'UNION.*SELECT.*FROM.*INFORMATION_SCHEMA',  # Schema probing
            r'EXEC\s*\(',
            r'EXECUTE\s*\(',
        ]
        
        for pattern in dangerous_patterns:
            if re.search(pattern, query_upper):
                return False, f"Query contains dangerous pattern: {pattern}"
        
        return True, ""
    
    @staticmethod
    def validate_api_key(api_key: str) -> Tuple[bool, str]:
        """Validate API key format."""
        if not api_key:
            return False, "API key cannot be empty"
        
        # Check minimum length
        if len(api_key) < 10:
            return False, "API key appears to be too short"
        
        # Check for suspicious patterns
        if api_key.lower() in ['test', 'demo', 'example', 'placeholder']:
            return False, "API key appears to be a placeholder"
        
        return True, ""
    
    @staticmethod
    def validate_project_id(project_id: str) -> Tuple[bool, str]:
        """Validate Google Cloud Project ID."""
        if not project_id:
            return False, "Project ID cannot be empty"
        
        # GCP project ID rules
        if not re.match(r'^[a-z][a-z0-9-]*[a-z0-9]$', project_id):
            return False, "Invalid project ID format"
        
        if len(project_id) < 6 or len(project_id) > 30:
            return False, "Project ID must be 6-30 characters"
        
        return True, ""
    
    @staticmethod
    def sanitize_input(text: str) -> str:
        """Sanitize user input by removing potentially dangerous content."""
        if not text:
            return ""
        
        # Remove control characters
        text = re.sub(r'[\x00-\x1f\x7f]', '', text)
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()


class SecurityValidator:
    """Additional security validations."""
    
    @staticmethod
    def check_rate_limits(user_id: str, operation: str) -> Tuple[bool, str]:
        """Check if user has exceeded rate limits."""
        # In a real implementation, this would check against a rate limiting store
        # For now, just return True
        return True, ""
    
    @staticmethod
    def validate_data_access(user_id: str, table_id: str) -> Tuple[bool, str]:
        """Validate if user has access to the requested table."""
        # In a real implementation, this would check user permissions
        # For now, just return True
        return True, ""
    
    @staticmethod
    def audit_log(user_id: str, operation: str, resource: str, success: bool):
        """Log security-relevant operations."""
        # In a real implementation, this would log to a security audit system
        pass


def validate_all_inputs(
    question: str,
    table_id: str,
    api_key: str,
    project_id: str
) -> Tuple[bool, List[str]]:
    """Validate all inputs at once."""
    errors = []
    
    # Validate each input
    validators = [
        (InputValidator.validate_question, question, "Question"),
        (InputValidator.validate_table_id, table_id, "Table ID"),
        (InputValidator.validate_api_key, api_key, "API Key"),
        (InputValidator.validate_project_id, project_id, "Project ID"),
    ]
    
    for validator_func, value, field_name in validators:
        is_valid, error_msg = validator_func(value)
        if not is_valid:
            errors.append(f"{field_name}: {error_msg}")
    
    return len(errors) == 0, errors