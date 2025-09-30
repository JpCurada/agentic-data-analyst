from typing import List, Dict, Any, Optional, Tuple
import re
from collections import Counter
from .conversation_memory import ConversationTurn, ConversationMemory


class ContextRetriever:
    """Retrieves relevant context from conversation history."""
    
    def __init__(self, conversation_memory: ConversationMemory):
        """Initialize context retriever."""
        self.memory = conversation_memory
    
    def retrieve_relevant_context(
        self, 
        current_question: str, 
        table_id: str, 
        max_context_items: int = 3
    ) -> Dict[str, Any]:
        """Retrieve the most relevant context for the current question."""
        context = {
            'similar_questions': [],
            'table_insights': {},
            'recent_context': '',
            'suggested_approach': '',
            'context_summary': ''
        }
        
        if not self.memory.has_context():
            return context
        
        # Get similar questions
        context['similar_questions'] = self._find_similar_questions(
            current_question, table_id, max_context_items
        )
        
        # Get table-specific insights
        context['table_insights'] = self.memory.get_table_context(table_id)
        
        # Get recent conversation context
        context['recent_context'] = self.memory.get_conversation_context(
            current_question, max_context_items
        )
        
        # Generate suggested approach
        context['suggested_approach'] = self._generate_suggested_approach(
            current_question, table_id
        )
        
        # Create context summary
        context['context_summary'] = self._create_context_summary(context)
        
        return context
    
    def _find_similar_questions(
        self, 
        current_question: str, 
        table_id: str, 
        max_items: int
    ) -> List[Dict[str, Any]]:
        """Find similar questions from conversation history."""
        similar_questions = []
        
        # Get related queries from memory
        related_turns = self.memory.get_related_queries(current_question, table_id)
        
        for turn in related_turns[:max_items]:
            similarity_score = self._calculate_similarity(
                current_question, turn.question
            )
            
            similar_questions.append({
                'question': turn.question,
                'sql_query': turn.sql_query,
                'summary': turn.executive_summary,
                'similarity_score': similarity_score,
                'timestamp': turn.timestamp.isoformat()
            })
        
        return similar_questions
    
    def _calculate_similarity(self, question1: str, question2: str) -> float:
        """Calculate similarity between two questions."""
        # Simple word-based similarity
        words1 = set(self._normalize_text(question1).split())
        words2 = set(self._normalize_text(question2).split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for comparison."""
        # Convert to lowercase and remove special characters
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _generate_suggested_approach(self, current_question: str, table_id: str) -> str:
        """Generate a suggested approach based on previous successful queries."""
        table_context = self.memory.get_table_context(table_id)
        
        if not table_context or not table_context.get('successful_queries'):
            return ""
        
        suggestions = []
        
        # Analyze query patterns
        query_types = table_context.get('query_types', [])
        key_columns = table_context.get('key_columns', [])
        
        if query_types:
            suggestions.append(f"Common query patterns for this table: {', '.join(query_types)}")
        
        if key_columns:
            suggestions.append(f"Frequently used columns: {', '.join(key_columns[:5])}")
        
        # Suggest similar approaches
        recent_successes = table_context.get('successful_queries', [])[-3:]
        if recent_successes:
            suggestions.append("Recent successful approaches:")
            for i, query in enumerate(recent_successes, 1):
                suggestions.append(f"{i}. {query['question']} -> {query['summary']}")
        
        return "\n".join(suggestions) if suggestions else ""
    
    def _create_context_summary(self, context: Dict[str, Any]) -> str:
        """Create a comprehensive context summary."""
        summary_parts = []
        
        # Check if we have context
        has_similar = bool(context['similar_questions'])
        has_table_insights = bool(context['table_insights'])
        has_recent = bool(context['recent_context'])
        
        if not any([has_similar, has_table_insights, has_recent]):
            return "No previous context available for this query."
        
        summary_parts.append("📋 Context Summary:")
        
        # Similar questions
        if has_similar:
            count = len(context['similar_questions'])
            summary_parts.append(f"• Found {count} similar question(s) from history")
        
        # Table insights
        if has_table_insights:
            insights = context['table_insights']
            total_queries = insights.get('total_queries', 0)
            summary_parts.append(f"• {total_queries} previous successful queries on this table")
            
            if insights.get('query_types'):
                types = ', '.join(insights['query_types'])
                summary_parts.append(f"• Common patterns: {types}")
        
        # Recent context
        if has_recent:
            summary_parts.append("• Recent conversation context available")
        
        return "\n".join(summary_parts)
    
    def get_context_for_prompt(self, current_question: str, table_id: str) -> str:
        """Get formatted context for including in prompts."""
        context = self.retrieve_relevant_context(current_question, table_id)
        
        if not any([
            context['similar_questions'],
            context['table_insights'],
            context['recent_context']
        ]):
            return ""
        
        prompt_context = []
        
        # Add recent conversation context
        if context['recent_context']:
            prompt_context.append("CONVERSATION CONTEXT:")
            prompt_context.append(context['recent_context'])
            prompt_context.append("")
        
        # Add similar questions
        if context['similar_questions']:
            prompt_context.append("SIMILAR PREVIOUS QUERIES:")
            for i, similar in enumerate(context['similar_questions'], 1):
                prompt_context.append(f"{i}. Question: \"{similar['question']}\"")
                prompt_context.append(f"   SQL: {similar['sql_query']}")
                prompt_context.append(f"   Result: {similar['summary']}")
                prompt_context.append("")
        
        # Add table insights
        if context['table_insights']:
            insights = context['table_insights']
            if insights.get('key_columns'):
                prompt_context.append("FREQUENTLY USED COLUMNS:")
                prompt_context.append(", ".join(insights['key_columns'][:10]))
                prompt_context.append("")
        
        # Add suggested approach
        if context['suggested_approach']:
            prompt_context.append("SUGGESTED APPROACH:")
            prompt_context.append(context['suggested_approach'])
            prompt_context.append("")
        
        if prompt_context:
            prompt_context.append("Use the above context to inform your response while ensuring it directly addresses the current question.")
        
        return "\n".join(prompt_context)
    
    def get_error_recovery_context(self, error_message: str, table_id: str) -> str:
        """Get context to help recover from errors."""
        recovery_context = []
        
        # Get successful queries for the same table
        table_context = self.memory.get_table_context(table_id)
        
        if table_context and table_context.get('successful_queries'):
            recovery_context.append("ERROR RECOVERY CONTEXT:")
            recovery_context.append("Previous successful queries for reference:")
            
            for query in table_context['successful_queries'][-3:]:
                recovery_context.append(f"• Question: {query['question']}")
                recovery_context.append(f"  SQL: {query['sql']}")
                recovery_context.append("")
        
        # Add general recovery suggestions
        if 'column' in error_message.lower() or 'field' in error_message.lower():
            if table_context and table_context.get('key_columns'):
                recovery_context.append("Available columns based on previous queries:")
                recovery_context.append(", ".join(table_context['key_columns']))
        
        return "\n".join(recovery_context)
    
    def get_follow_up_suggestions(self, current_question: str, table_id: str) -> List[str]:
        """Get follow-up question suggestions based on context."""
        suggestions = []
        
        # Get table context
        table_context = self.memory.get_table_context(table_id)
        
        if not table_context:
            return suggestions
        
        # Base suggestions on previous successful queries
        successful_queries = table_context.get('successful_queries', [])
        
        # Extract common themes
        themes = Counter()
        for query in successful_queries:
            words = self._normalize_text(query['question']).split()
            for word in words:
                if len(word) > 3:  # Skip short words
                    themes[word] += 1
        
        # Generate suggestions based on themes
        common_themes = [theme for theme, count in themes.most_common(5)]
        
        for theme in common_themes:
            if theme not in self._normalize_text(current_question):
                suggestions.append(f"What about {theme} analysis?")
        
        # Add pattern-based suggestions
        query_types = table_context.get('query_types', [])
        if 'aggregation' in query_types:
            suggestions.append("Show me aggregated data by different dimensions")
        if 'filtering' in query_types:
            suggestions.append("Filter the data by specific criteria")
        if 'sorting' in query_types:
            suggestions.append("Show top/bottom results")
        
        return suggestions[:3]  # Return top 3 suggestions