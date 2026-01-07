"""
Reasoning-based adapter selection.

Uses base model to analyze queries and select appropriate adapters.
Includes confidence scoring, multi-adapter routing, and fallback logic.
"""

import logging
from typing import Dict, Any, List, Optional
import re

logger = logging.getLogger(__name__)


class AdapterSelector:
    """
    Reasoning-based adapter selection using base model.
    
    Analyzes user queries to determine which adapter(s) to use.
    """
    
    def __init__(self, runtime, adapter_manager):
        """
        Initialize adapter selector.
        
        Args:
            runtime: Runtime instance for reasoning
            adapter_manager: AdapterManager instance
        """
        self.runtime = runtime
        self.adapter_manager = adapter_manager
        
        # Adapter selection patterns (fallback if reasoning fails)
        self.patterns = {
            'ocr': [
                r'extract.*text.*image',
                r'read.*image',
                r'ocr',
                r'text.*from.*picture',
            ],
            'vision': [
                r'classify.*image',
                r'what.*in.*image',
                r'describe.*image',
                r'identify.*image',
                r'vision',
            ],
            'code': [
                r'write.*code',
                r'python.*function',
                r'implement',
                r'debug',
                r'fix.*code',
                r'program',
            ],
            'math': [
                r'solve',
                r'calculate',
                r'equation',
                r'math',
                r'compute',
                r'\d+\s*[\+\-\*\/\^]\s*\d+',
            ],
            'knowledge': [
                r'what is',
                r'what does',
                r'what are',
                r'explain',
                r'tell me about',
                r'knowledge',
                r'information about',
                r'document',
                r'uploaded',
                r'according to',
                r'based on',
                r'from the',
                r'in the file',
                r'neural network',
                r'machine learning',
                r'how does',
                r'why does',
                r'describe',
                r'definition',
            ],
            'summary': [
                r'summarize',
                r'summary',
                r'tldr',
                r'brief',
                r'overview',
            ],
            'reader': [
                r'read.*file',
                r'analyze.*file',
                r'explain.*file',
                r'inspect.*file',
                r'content.*of',
            ],
        }
    
    def select_adapter(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Select appropriate adapter for query.
        
        Args:
            query: User query
            context: Optional context information
            
        Returns:
            Selection result with adapter name and confidence
        """
        # Try reasoning-based selection first
        selection = self._reasoning_selection(query, context)
        
        if selection['confidence'] < 0.5:
            # Fall back to pattern matching
            logger.debug("Low confidence in reasoning, using pattern matching")
            selection = self._pattern_selection(query)
        
        logger.info(f"Selected adapter '{selection['adapter']}' "
                   f"with confidence {selection['confidence']:.2f}")
        
        return selection
    
    def _reasoning_selection(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Use base model reasoning to select adapter.
        
        Args:
            query: User query
            context: Optional context
            
        Returns:
            Selection with adapter and confidence
        """
        # Get available adapters
        adapters = self.adapter_manager.list_adapters()
        adapter_names = [a['name'] for a in adapters]
        adapter_list = ", ".join(adapter_names)
        
        # Create reasoning prompt
        system_prompt = (
            "You are a precise routing assistant. Classify the user's request into EXACTLY ONE "
            f"of these categories: [{adapter_list}, none].\n\n"
            "Category definitions:\n"
            "- 'ocr': Extract text from an image/picture.\n"
            "- 'vision': Questions about image content (what is in this image).\n"
            "- 'code': ONLY for programming/coding tasks (write Python code, debug function, explain algorithm). NOT for stories, creative writing, or searching for information.\n"
            "- 'math': Calculations or solving equations.\n"
            "- 'knowledge': Factual questions, finding information in documents, explaining concepts, or external retrieval.\n"
            "- 'summary': Summarizing provided text.\n"
            "- 'reader': Reading, analyzing, or explaining the contents of specific files (e.g., 'read this file', 'analyze main.py').\n"
            "- 'none': General conversation, greetings, creative writing (stories, poems, essays), opinions, or if unsure.\n\n"
            "IMPORTANT: 'Write me a story' or 'Tell me a tale' = none (creative writing, NOT code)\n"
            "IMPORTANT: 'Find me X' or 'What is X' = knowledge (finding info, NOT code)\n\n"
            "Respond with ONLY the category name, nothing else."
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Query: '{query}'\nCategory:"}
        ]
        
        try:
            # Run inference with base model (no adapter needed for this choice)
            current_adapter = self.adapter_manager.get_current_adapter()
            if current_adapter:
                self.adapter_manager.unload_adapter(current_adapter)
            
            # Use chat method for reasoning
            result = self.runtime.chat(
                messages=messages,
                max_tokens=10,
                temperature=0.0,  # Zero temperature for maximum determinism
                top_p=1.0 # Greedy decoding
            )
            
            selected_text = result.get('text', '').strip().lower()
            
            # Clean response (remove punctuation, extra spaces)
            cleaned_text = re.sub(r'[^\w\s]', '', selected_text).strip()
            
            # Log what the router model returned for debugging
            logger.info(f"Router response: '{cleaned_text}'")
            
            # Split into words/tokens for exact matching
            response_tokens = set(cleaned_text.split())
            
            # Exact matching: check if any adapter name is an exact token match
            found_adapter = None
            for name in adapter_names:
                if name in response_tokens:  # Exact word match, not substring
                    found_adapter = name
                    break
            
            if found_adapter:
                return {
                    'adapter': found_adapter,
                    'confidence': 0.9,
                    'method': 'reasoning'
                }
            elif 'none' in cleaned_text:
                 return {
                    'adapter': None,
                    'confidence': 0.8,
                    'method': 'reasoning'
                }
            else:
                # If model answers the question instead of classifying, 
                # or outputs garbage, assume it's general conversation.
                logger.debug(f"Router output '{selected_text}' did not match any adapter. Defaulting to 'none'.")
                return {
                    'adapter': None,
                    'confidence': 0.5,
                    'method': 'reasoning_default'
                }
        
        except Exception as e:
            logger.error(f"Reasoning selection failed: {e}")
            return {
                'adapter': None,
                'confidence': 0.0,
                'method': 'reasoning_error'
            }
    
    def _pattern_selection(self, query: str) -> Dict[str, Any]:
        """
        Use pattern matching to select adapter.
        
        Args:
            query: User query
            
        Returns:
            Selection with adapter and confidence
        """
        query_lower = query.lower()
        
        # Check patterns for each adapter
        scores = {}
        
        for adapter_name, patterns in self.patterns.items():
            score = 0
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    score += 1
            scores[adapter_name] = score
        
        # Find best match
        if scores:
            best_adapter = max(scores, key=scores.get)
            best_score = scores[best_adapter]
            
            if best_score > 0:
                # Normalize confidence (max 0.8 for pattern matching)
                confidence = min(0.8, best_score * 0.3)
                
                return {
                    'adapter': best_adapter,
                    'confidence': confidence,
                    'method': 'pattern_matching'
                }
        
        # No clear match
        return {
            'adapter': None,
            'confidence': 0.0,
            'method': 'no_match'
        }
    
    def select_multi_adapter(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Select multiple adapters for complex queries.
        
        Args:
            query: User query
            context: Optional context
            
        Returns:
            List of adapter selections with confidence scores
        """
        # For now, just return single adapter
        # Future: implement multi-step reasoning
        selection = self.select_adapter(query, context)
        
        if selection['adapter']:
            return [selection]
        else:
            return []
    
    def get_adapter_for_task(self, task_type: str) -> Optional[str]:
        """
        Get adapter name for specific task type.
        
        Args:
            task_type: Task type (summarize, code, math, etc.)
            
        Returns:
            Adapter name or None
        """
        task_mapping = {
            'summarize': 'summary',
            'code': 'code',
            'math': 'math',
            'ocr': 'ocr',
            'vision': 'vision',
            'classify': 'vision',
            'answer_question': 'knowledge',
            'retrieve_knowledge': 'knowledge',
            'read': 'reader',
            'analyze': 'reader',
        }
        
        return task_mapping.get(task_type.lower())
