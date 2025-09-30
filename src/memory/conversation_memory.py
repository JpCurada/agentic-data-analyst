from typing import List, Dict, Any, Optional
from datetime import datetime
import json
from dataclasses import dataclass, asdict
from ..constants import MAX_ROWS_DISPLAY


@dataclass
class ConversationTurn:
    """Represents a single conversation turn."""
    timestamp: datetime
    question: str
    table_id: str
    sql_query: str
    query_results: List[Dict[str, Any]]
    executive_summary: str
    success: bool
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'timestamp': self.timestamp.isoformat(),
            'question': self.question,
            'table_id': self.table_id,
            'sql_query': self.sql_query,
            'query_results': self.query_results[:5] if self.query_results else [],  # Limit for memory
            'executive_summary': self.executive_summary,
            'success': self.success,
            'error': self.error
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ConversationTurn':
        """Create from dictionary."""
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)


class ConversationMemory:
    """Manages conversation history and context."""
    
    def __init__(self, max_turns: int = 10):
        """Initialize conversation memory."""
        self.max_turns = max_turns
        self.conversation_history: List[ConversationTurn] = []
        self.current_session_id = self._generate_session_id()
    
    def _generate_session_id(self) -> str:
        """Generate a unique session ID."""
        return f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    def add_turn(
        self,
        question: str,
        table_id: str,
        sql_query: str,
        query_results: List[Dict[str, Any]],
        executive_summary: str,
        success: bool,
        error: Optional[str] = None
    ) -> None:
        """Add a new conversation turn."""
        turn = ConversationTurn(
            timestamp=datetime.now(),
            question=question,
            table_id=table_id,
            sql_query=sql_query,
            query_results=query_results,
            executive_summary=executive_summary,
            success=success,
            error=error
        )
        
        self.conversation_history.append(turn)
        
        # Keep only the most recent turns
        if len(self.conversation_history) > self.max_turns:
            self.conversation_history = self.conversation_history[-self.max_turns:]
    
    def get_conversation_context(self, current_question: str, max_context_turns: int = 3) -> str:
        """Get relevant conversation context for the current question."""
        if not self.conversation_history:
            return ""
        
        # Get the most recent successful turns
        recent_turns = [
            turn for turn in self.conversation_history[-max_context_turns:]
            if turn.success
        ]
        
        if not recent_turns:
            return ""
        
        context_parts = ["Previous conversation context:"]
        
        for i, turn in enumerate(recent_turns, 1):
            context_parts.append(f"\n{i}. User asked: \"{turn.question}\"")
            context_parts.append(f"   SQL generated: {turn.sql_query}")
            context_parts.append(f"   Result: {turn.executive_summary}")
        
        context_parts.append(f"\nCurrent question: \"{current_question}\"")
        context_parts.append("Please use the context above to provide a more informed response.")
        
        return "\n".join(context_parts)
    
    def get_related_queries(self, current_question: str, table_id: str) -> List[ConversationTurn]:
        """Get previous queries related to the current question and table."""
        if not self.conversation_history:
            return []
        
        related_turns = []
        current_words = set(current_question.lower().split())
        
        for turn in self.conversation_history:
            # Must be from the same table and successful
            if turn.table_id != table_id or not turn.success:
                continue
            
            # Check for word overlap
            turn_words = set(turn.question.lower().split())
            overlap = len(current_words.intersection(turn_words))
            
            if overlap >= 2:  # At least 2 common words
                related_turns.append(turn)
        
        # Sort by relevance (word overlap) and recency
        related_turns.sort(
            key=lambda t: (
                len(set(current_question.lower().split()).intersection(
                    set(t.question.lower().split())
                )),
                t.timestamp
            ),
            reverse=True
        )
        
        return related_turns[:3]  # Return top 3 most relevant
    
    def get_table_context(self, table_id: str) -> Dict[str, Any]:
        """Get context specific to a table from previous queries."""
        table_turns = [
            turn for turn in self.conversation_history
            if turn.table_id == table_id and turn.success
        ]
        
        if not table_turns:
            return {}
        
        # Collect insights about the table
        insights = {
            'total_queries': len(table_turns),
            'common_patterns': [],
            'successful_queries': [],
            'key_columns': set(),
            'query_types': set()
        }
        
        for turn in table_turns:
            insights['successful_queries'].append({
                'question': turn.question,
                'sql': turn.sql_query,
                'summary': turn.executive_summary
            })
            
            # Extract column names from SQL
            sql_upper = turn.sql_query.upper()
            if 'SELECT' in sql_upper and 'FROM' in sql_upper:
                # Simple column extraction (can be improved)
                select_part = sql_upper.split('FROM')[0].replace('SELECT', '').strip()
                for word in select_part.split(','):
                    word = word.strip().split(' ')[0]  # Get column name before alias
                    if word and word not in ['*', 'COUNT', 'SUM', 'AVG', 'MAX', 'MIN']:
                        insights['key_columns'].add(word.lower())
            
            # Identify query patterns
            if 'GROUP BY' in sql_upper:
                insights['query_types'].add('aggregation')
            if 'ORDER BY' in sql_upper:
                insights['query_types'].add('sorting')
            if 'WHERE' in sql_upper:
                insights['query_types'].add('filtering')
        
        insights['key_columns'] = list(insights['key_columns'])
        insights['query_types'] = list(insights['query_types'])
        
        return insights
    
    def get_conversation_summary(self) -> str:
        """Get a summary of the current conversation."""
        if not self.conversation_history:
            return "No previous conversation history."
        
        total_turns = len(self.conversation_history)
        successful_turns = len([t for t in self.conversation_history if t.success])
        
        summary_parts = [
            f"Conversation Summary ({self.current_session_id}):",
            f"- Total questions asked: {total_turns}",
            f"- Successful analyses: {successful_turns}",
        ]
        
        if successful_turns > 0:
            # Get tables queried
            tables = list(set(t.table_id for t in self.conversation_history if t.success))
            summary_parts.append(f"- Tables analyzed: {len(tables)}")
            
            # Get recent topics
            recent_questions = [
                t.question for t in self.conversation_history[-3:]
                if t.success
            ]
            if recent_questions:
                summary_parts.append("- Recent topics:")
                for q in recent_questions:
                    summary_parts.append(f"  • {q}")
        
        return "\n".join(summary_parts)
    
    def clear_history(self) -> None:
        """Clear conversation history."""
        self.conversation_history.clear()
        self.current_session_id = self._generate_session_id()
    
    def export_history(self) -> List[Dict[str, Any]]:
        """Export conversation history as JSON-serializable data."""
        return [turn.to_dict() for turn in self.conversation_history]
    
    def import_history(self, history_data: List[Dict[str, Any]]) -> None:
        """Import conversation history from data."""
        self.conversation_history = [
            ConversationTurn.from_dict(turn_data)
            for turn_data in history_data
        ]
    
    def get_last_successful_query(self, table_id: str) -> Optional[ConversationTurn]:
        """Get the last successful query for a specific table."""
        for turn in reversed(self.conversation_history):
            if turn.table_id == table_id and turn.success:
                return turn
        return None
    
    def has_context(self) -> bool:
        """Check if there's any conversation context available."""
        return len(self.conversation_history) > 0
    
    def get_context_for_error_recovery(self, current_error: str) -> str:
        """Get context to help with error recovery based on previous successful queries."""
        if not self.conversation_history:
            return ""
        
        # Find similar errors that were resolved
        successful_turns = [t for t in self.conversation_history if t.success]
        
        if not successful_turns:
            return ""
        
        context = "Based on previous successful queries, you might want to consider:\n"
        
        # Get patterns from successful queries
        for turn in successful_turns[-3:]:  # Last 3 successful
            context += f"- Previous successful approach: {turn.question} -> {turn.sql_query}\n"
        
        return context