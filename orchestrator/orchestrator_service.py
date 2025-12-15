"""
Refactored orchestrator service using adapter-based architecture.

Integrates:
- Unified runtime (llama.cpp/vLLM)
- Adapter management
- Reasoning-based adapter selection
- Backward compatibility with existing API
"""

import logging
from typing import Dict, List, Optional, Any, Union
import yaml
from pathlib import Path

# Import new runtime and adapter systems
from runtime import UnifiedInference
from orchestrator.adapter_manager import AdapterManager
from orchestrator.adapter_selector import AdapterSelector

# Import existing systems (preserved)
from knowledge_base.ingest import DocumentIngestion
from mcp_server.server import MCPServer
from utils.logging import get_logger
from utils.memory_monitor import get_memory_monitor, log_memory

logger = get_logger(__name__)


class OrchestratorService:
    """
    Refactored orchestrator using adapter-based architecture.
    
    Maintains backward compatibility while using new runtime system.
    """
    
    def __init__(self, config_path: Union[str, Dict] = "configs/runtime.yaml"):
        """
        Initialize orchestrator service.
        
        Args:
            config_path: Path to configuration file OR configuration dictionary
        """
        # Load configuration
        if isinstance(config_path, dict):
            self.config = config_path
            self.config_path = "merged_config" # Virtual path
            self.use_new_config = True # Assuming dict implies new format
            
            # Initialize config attributes for dict input
            self.orch_config = self.config.get('orchestrator', {})
            self.runtime_config = self.config
            self.base_model_config = self.config.get('base_model', {})
            self.adapter_config = {
                'config_path': 'configs/adapters.yaml',
                'max_loaded': self.orch_config.get('max_loaded_models', 1),
                'auto_unload': self.orch_config.get('auto_unload', True),
            }
        else:
            self.config = self._load_config(config_path)
            self.config_path = config_path
            # Determine if using new multi-file config or old single file
            self.use_new_config = self._is_new_config_format()
        
        if self.use_new_config and isinstance(config_path, str):
            logger.info("Using new multi-file configuration")
            self._load_new_config()
        elif not self.use_new_config:
            logger.info("Using legacy single-file configuration")
            self._load_legacy_config()
        
        # Initialize unified runtime
        self.runtime = UnifiedInference(self.runtime_config)
        self.runtime.initialize()
        
        # Initialize adapter management
        adapter_config_path = self.adapter_config.get('config_path', 'configs/adapters.yaml')
        max_loaded = self.adapter_config.get('max_loaded', 1)
        auto_unload = self.adapter_config.get('auto_unload', True)
        
        self.adapter_manager = AdapterManager(
            runtime=self.runtime,
            config_path=adapter_config_path,
            max_loaded=max_loaded,
            auto_unload=auto_unload
        )
        
        self.adapter_selector = AdapterSelector(
            runtime=self.runtime,
            adapter_manager=self.adapter_manager
        )
        
        # Load base model
        self._load_base_model()
        
        # Load system prompt and routing rules
        self.system_prompt = self._load_system_prompt()
        self.routing_rules = self._load_routing_rules()
        
        # Initialize knowledge base (preserved)
        self.knowledge_base = DocumentIngestion(config_path)
        
        # Initialize MCP Server (preserved)
        self.mcp_server = MCPServer(config_path)
        
        # Memory monitoring (preserved)
        memory_threshold = self.orch_config.get('memory_threshold_mb', 6144)
        self.memory_monitor = get_memory_monitor(memory_threshold)
        self.log_memory = self.config.get('logging', {}).get('log_memory_usage', False)
        self.memory_log_interval = self.config.get('logging', {}).get('memory_log_interval', 10)
        self.operation_count = 0
        
        # Track last active path for file operations (preserved)
        self.last_active_path = None
        
        logger.info("OrchestratorService initialized with adapter system")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _is_new_config_format(self) -> bool:
        """Check if using new multi-file config format."""
        # New format has 'base_model' or references to configs/ directory
        if 'base_model' in self.config:
            return True
        if 'runtime' in self.config and isinstance(self.config['runtime'], dict):
            if 'base_model' in self.config['runtime']:
                return True
        return False
    
    def _load_new_config(self):
        """Load new multi-file configuration."""
        # Load system config
        system_config_path = Path('configs/system.yaml')
        if system_config_path.exists():
            with open(system_config_path, 'r') as f:
                system_config = yaml.safe_load(f)
            self.orch_config = system_config.get('orchestrator', {})
        else:
            self.orch_config = self.config.get('orchestrator', {})
        
        # Load runtime config
        runtime_config_path = Path('configs/runtime.yaml')
        if runtime_config_path.exists():
            with open(runtime_config_path, 'r') as f:
                runtime_config = yaml.safe_load(f)
            self.runtime_config = runtime_config
            self.base_model_config = runtime_config.get('base_model', {})
        else:
            self.runtime_config = {}
            self.base_model_config = self.config.get('base_model', {})
        
        # Adapter config
        self.adapter_config = {
            'config_path': 'configs/adapters.yaml',
            'max_loaded': self.orch_config.get('max_loaded_models', 1),
            'auto_unload': self.orch_config.get('auto_unload', True),
        }
    
    def _load_legacy_config(self):
        """Load legacy single-file configuration."""
        self.orch_config = self.config.get('orchestrator', {})
        self.runtime_config = {}
        
        # Map old config to new runtime config
        if 'models' in self.config and 'orchestrator' in self.config['models']:
            old_model_config = self.config['models']['orchestrator']
            self.base_model_config = {
                'path': old_model_config.get('path', ''),
                'context_length': old_model_config.get('max_length', 2048),
            }
        else:
            self.base_model_config = {}
        
        # Adapter config from orchestrator settings
        self.adapter_config = {
            'config_path': 'configs/adapters.yaml',
            'max_loaded': self.orch_config.get('max_loaded_models', 1),
            'auto_unload': self.orch_config.get('auto_unload', True),
        }
    
    def _load_base_model(self):
        """Load base model into runtime."""
        # Check if multi-model mode is enabled
        multi_model_config = self.runtime_config.get('multi_model', {})
        if multi_model_config.get('enabled', False):
            logger.info("Multi-model mode is enabled - router will be loaded automatically")
            logger.info("Skipping base model loading")
            return True
        
        # Legacy single-model mode
        import platform
        
        # Detect if we should use HuggingFace model (Windows + CUDA)
        use_huggingface = False
        try:
            import torch
            if torch.cuda.is_available() and platform.system() == "Windows":
                use_huggingface = True
                logger.info("Detected Windows + CUDA: using HuggingFace model")
        except ImportError:
            pass
        
        # Select appropriate model path
        if use_huggingface:
            model_path = self.base_model_config.get('cuda_path', 'Qwen/Qwen2.5-3B-Instruct')
            logger.info(f"Using HuggingFace model: {model_path}")
        else:
            model_path = self.base_model_config.get('path', '')
        
        context_length = self.base_model_config.get('context_length', 2048)
        
        if not model_path:
            logger.warning("No base model path configured, using default")
            model_path = "models/base/qwen2.5-7b/model.gguf" if not use_huggingface else "Qwen/Qwen2.5-3B-Instruct"
        
        # For GGUF models, check file exists
        if not use_huggingface:
            model_path_obj = Path(model_path)
            if not model_path_obj.exists():
                logger.error(f"Base model not found: {model_path}")
                logger.info("Please download or convert base model. See MIGRATION.md")
                return False
        
        logger.info(f"Loading base model: {model_path}")
        success = self.runtime.load_base_model(
            str(model_path) if not use_huggingface else model_path,
            context_length=context_length
        )
        
        if success:
            logger.info("Base model loaded successfully")
        else:
            logger.error("Failed to load base model")
        
        return success

    
    def _load_system_prompt(self) -> str:
        """Load system prompt for orchestrator."""
        prompt_path = Path(self.orch_config.get('system_prompt', 'orchestrator/prompts/system_orchestrator_prompt.txt'))
        if prompt_path.exists():
            with open(prompt_path, 'r') as f:
                return f.read()
        return "You are a helpful AI assistant."
    
    def _load_routing_rules(self) -> dict:
        """Load routing rules from YAML."""
        rules_path = Path(self.orch_config.get('routing_rules', 'configs/orchestration_rules.yaml'))
        if rules_path.exists():
            with open(rules_path, 'r') as f:
                return yaml.safe_load(f)
        return {}
    
    def route_request(self, user_query: str, context: Optional[Dict] = None) -> Dict:
        """
        Route user request to appropriate adapter.
        
        Args:
            user_query: User's query
            context: Optional context
            
        Returns:
            Routing decision
        """
        # Extract and track file paths (preserved functionality)
        path = self._extract_path(user_query)
        if path:
            self.last_active_path = path
        
        if not path and context and 'history' in context:
            for item in reversed(context['history']):
                hist_query = item.get('query', '')
                hist_path = self._extract_path(hist_query)
                if hist_path:
                    self.last_active_path = hist_path
                    break
        
        # Use adapter selector for intelligent routing
        selection = self.adapter_selector.select_adapter(user_query, context)
        
        # Map adapter selection to routing decision format
        adapter_name = selection.get('adapter')
        
        if adapter_name:
            # Map adapter to intent and action
            adapter_to_intent = {
                'summary': 'summarize',
                'code': 'code',
                'math': 'math',
                'ocr': 'ocr',
                'vision': 'vision',
                'knowledge': 'answer_question',
            }
            
            intent = adapter_to_intent.get(adapter_name, adapter_name)
            
            return {
                'intent': intent,
                'adapter': adapter_name,
                'confidence': selection.get('confidence', 0.5),
                'method': selection.get('method', 'unknown'),
                'routing_decision': {
                    'model': adapter_name,
                    'action': self._get_action_for_adapter(adapter_name),
                    'parameters': {}
                }
            }
        else:
            # No specific adapter needed - use fallback routing
            return self._fallback_routing(user_query)
    
    def _get_action_for_adapter(self, adapter_name: str) -> str:
        """Get default action for adapter."""
        action_map = {
            'summary': 'summarize',
            'code': 'generate',
            'math': 'solve',
            'ocr': 'extract_text',
            'vision': 'classify',
            'knowledge': 'answer',
        }
        return action_map.get(adapter_name, 'process')
    
    def _fallback_routing(self, user_query: str) -> Dict:
        """Fallback routing based on keyword matching (preserved)."""
        query_lower = user_query.lower()
        
        # File operations
        if 'list files' in query_lower or 'list directory' in query_lower:
            path = self._extract_path(user_query) or '.'
            return {
                'intent': 'tool_use',
                'routing_decision': {
                    'model': 'file_tools',
                    'action': 'list_directory',
                    'parameters': {'path': path}
                }
            }
        elif 'read file' in query_lower or 'cat ' in query_lower:
            path = self._extract_path(user_query)
            if path:
                return {
                    'intent': 'tool_use',
                    'routing_decision': {
                        'model': 'file_tools',
                        'action': 'read_file',
                        'parameters': {'path': path}
                    }
                }
        elif 'search in' in query_lower or 'find in' in query_lower:
            path = self._extract_path(user_query) or getattr(self, 'last_active_path', '.')
            content_search = None
            if 'find' in query_lower:
                parts = user_query.split('find')
                if len(parts) > 1:
                    content_search = parts[1].strip().split(' in ')[0].strip()
            

            return {
                'intent': 'tool_use',
                'routing_decision': {
                    'model': 'file_tools',
                    'action': 'search_files',
                    'parameters': {
                        'directory': path,
                        'pattern': '*',
                        'content_search': content_search
                    }
                }
            }
        
        # Time and Date
        elif any(word in query_lower for word in ['time', 'clock']) and 'what' in query_lower:
             return {
                'intent': 'tool_use',
                'routing_decision': {
                    'model': 'time_tools',
                    'action': 'get_current_time',
                    'parameters': {}
                }
            }
        elif 'date' in query_lower and ('what' in query_lower or 'current' in query_lower or 'today' in query_lower):
             return {
                'intent': 'tool_use',
                'routing_decision': {
                    'model': 'time_tools',
                    'action': 'get_current_date',
                    'parameters': {}
                }
            }
        
        # Greetings/conversation
        elif any(word in query_lower for word in ['hi', 'hello', 'hey', 'greetings']):
            return {
                'intent': 'greeting',
                'routing_decision': {
                    'model': 'orchestrator',
                    'action': 'chat',
                    'parameters': {}
                }
            }
        
        # Default to knowledge/QA
        else:
            return {
                'intent': 'answer_question',
                'adapter': 'knowledge',
                'routing_decision': {
                    'model': 'knowledge',
                    'action': 'answer',
                    'parameters': {}
                }
            }
    
    def _extract_path(self, text: str) -> Optional[str]:
        """Extract file path from text (preserved)."""
        import re
        quoted = re.search(r'"([^"]+)"', text)
        if quoted:
            return quoted.group(1)
        
        quoted_single = re.search(r"'([^']+)'", text)
        if quoted_single:
            return quoted_single.group(1)
        
        words = text.split()
        for word in reversed(words):
            if '/' in word or '\\' in word or ':' in word or '.' in word:
                return word.strip('",\'')
        
        return None
    
    def execute(self, user_query: str, context: Optional[Dict] = None) -> Dict:
        """
        Execute user request end-to-end.
        
        Args:
            user_query: User's query
            context: Optional context
            
        Returns:
            Execution result
        """
        # Route the request
        routing = self.route_request(user_query, context)
        
        # Execute based on routing
        if routing.get('multi_step', False):
            return self._execute_multi_step(routing, user_query, context)
        else:
            return self._execute_single_step(routing, user_query, context)
    
    def _execute_single_step(self, routing: Dict, user_query: str, context: Optional[Dict]) -> Dict:
        """Execute single-step request with adapter."""
        decision = routing.get('routing_decision', {})
        model_name = decision.get('model')
        action = decision.get('action')
        parameters = decision.get('parameters', {})
        adapter_name = routing.get('adapter')
        
        try:
            # Handle knowledge base
            if model_name == 'knowledge_base':
                results = self.knowledge_base.search(user_query, top_k=parameters.get('top_k', 5))
                return {
                    'success': True,
                    'intent': routing.get('intent'),
                    'model': model_name,
                    'result': results
                }
            
            # Handle file tools
            if model_name == 'file_tools' or model_name == 'time_tools':
                result = self._execute_file_tool(action, parameters)
                return {
                    'success': True,
                    'intent': routing.get('intent'),
                    'model': model_name,
                    'action': action,
                    'result': result
                }
            
            # Handle orchestrator self-execution (chat/greeting)
            if model_name == 'orchestrator':
                return self._execute_orchestrator_action(action, user_query, parameters)
            
            # Handle adapter-based execution
            if adapter_name:
                # For knowledge adapter, automatically search and inject KB context (RAG)
                if adapter_name == 'knowledge':
                    try:
                        kb_results = self.knowledge_base.search(user_query, top_k=3)
                        if kb_results:
                            # Build context from search results
                            context_texts = []
                            for r in kb_results:
                                text = r.get('text', '')
                                score = r.get('score', 0)
                                if score > 0.3 and text:  # Only include relevant results
                                    context_texts.append(text)
                            
                            if context_texts:
                                kb_context = "\n\n---\n\n".join(context_texts)
                                # Inject into context for prompt building
                                if context is None:
                                    context = {}
                                context['kb_context'] = kb_context
                                logger.info(f"RAG: Injected {len(context_texts)} context chunks for query")
                    except Exception as e:
                        logger.warning(f"RAG context retrieval failed: {e}")
                
                # Try to load adapter
                adapter_loaded = self.adapter_manager.load_adapter(adapter_name)
                
                if adapter_loaded:
                    # Execute with adapter
                    result = self._execute_with_adapter(adapter_name, action, user_query, parameters, context)
                    
                    return {
                        'success': True,
                        'intent': routing.get('intent'),
                        'model': adapter_name,
                        'adapter': adapter_name,
                        'action': action,
                        'result': result
                    }
                else:
                    # Adapter not available - fall back to base model
                    logger.warning(f"Adapter '{adapter_name}' not available, using base model")
                    result = self._execute_with_base_model(adapter_name, action, user_query, parameters, context)
                    
                    return {
                        'success': True,
                        'intent': routing.get('intent'),
                        'model': 'base_model',
                        'adapter': None,
                        'action': action,
                        'result': result,
                        'fallback': True
                    }
            
            return {
                'success': False,
                'error': f'Unknown model: {model_name}'
            }
        
        except Exception as e:
            logger.error(f"Error executing request: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _execute_with_adapter(
        self,
        adapter_name: str,
        action: str,
        query: str,
        parameters: Dict,
        context: Optional[Dict]
    ) -> Any:
        """Execute action using loaded adapter."""
        # Build prompt based on adapter type and action
        prompt = self._build_adapter_prompt(adapter_name, action, query, parameters, context)
        
        # Run inference
        result = self.runtime.infer(
            prompt=prompt,
            max_tokens=parameters.get('max_tokens', 512),
            temperature=parameters.get('temperature', 0.7),
            top_p=parameters.get('top_p', 0.9)
        )
        
        raw_text = result.get('text', '')
        
        # Strip thinking tokens for clean output
        return self._strip_thinking_tokens(raw_text)
    
    def _build_adapter_prompt(
        self,
        adapter_name: str,
        action: str,
        query: str,
        parameters: Dict,
        context: Optional[Dict]
    ) -> str:
        """Build prompt for adapter based on action."""
        if adapter_name == 'summary':
            return f"Summarize the following text concisely:\n\n{query}\n\nSummary:"
        
        elif adapter_name == 'code':
            return f"Write clean, well-documented code for the following request:\n\n{query}\n\nCode:"
        
        elif adapter_name == 'math':
            return f"Solve the following mathematical problem step by step:\n\n{query}\n\nSolution:"
        
        elif adapter_name == 'knowledge':
            # Check for RAG context (from knowledge base search)
            kb_context = context.get('kb_context', '') if context else ''
            context_text = context.get('context', '') if context else ''
            
            # Combine RAG context with any provided context
            full_context = kb_context or context_text
            
            if full_context:
                return f"""Use the following context to answer the question. If the answer is in the context, use it. If not, say you don't have that information.

Context:
{full_context}

Question: {query}

Answer:"""
            else:
                return f"Question: {query}\n\nAnswer:"
        
        else:
            return query
    
    def _execute_with_base_model(
        self,
        intended_adapter: str,
        action: str,
        query: str,
        parameters: Dict,
        context: Optional[Dict]
    ) -> Any:
        """Execute action using base model (fallback when adapter unavailable)."""
        # Build prompt for adapter based on action
        prompt_content = self._build_adapter_prompt(intended_adapter, action, query, parameters, context)
        
        # Construct chat messages
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant. Answer concisely and accurately."},
            {"role": "user", "content": prompt_content}
        ]
        
        # Run inference with chat templating
        result = self.runtime.chat(
            messages=messages,
            max_tokens=parameters.get('max_tokens', 512),
            temperature=parameters.get('temperature', 0.7),
            top_p=parameters.get('top_p', 0.9)
        )
        
        raw_text = result.get('text', '')
        
        # Strip thinking tokens for clean output
        return self._strip_thinking_tokens(raw_text)
    
    def _execute_multi_step(self, routing: Dict, user_query: str, context: Optional[Dict]) -> Dict:
        """Execute multi-step request (preserved)."""
        steps = routing.get('steps', [])
        results = []
        
        for step in steps:
            model_name = step.get('model')
            action = step.get('action')
            parameters = step.get('parameters', {})
            
            try:
                # Create single-step routing for this step
                step_routing = {
                    'intent': step.get('intent', 'unknown'),
                    'adapter': model_name,
                    'routing_decision': {
                        'model': model_name,
                        'action': action,
                        'parameters': parameters
                    }
                }
                
                result = self._execute_single_step(step_routing, user_query, context)
                results.append({
                    'step': step.get('step'),
                    'model': model_name,
                    'result': result.get('result')
                })
            except Exception as e:
                logger.error(f"Error in step {step.get('step')}: {e}")
                results.append({
                    'step': step.get('step'),
                    'error': str(e)
                })
        
        return {
            'success': True,
            'intent': routing.get('intent'),
            'multi_step': True,
            'results': results
        }
    
    def _execute_file_tool(self, action: str, parameters: Dict) -> Any:
        """Execute file tool via MCP Server (preserved)."""
        try:
            return self.mcp_server.call_tool(action, **parameters)
        except Exception as e:
            logger.error(f"Error executing file tool {action}: {e}")
            return f"Error: {str(e)}"
    
    def _execute_orchestrator_action(self, action: str, query: str, parameters: Dict) -> Dict:
        """Execute action using orchestrator (chat/greeting)."""
        if action == 'chat':
            response = self._generate_chat_response(query, parameters)
            return {
                'success': True,
                'intent': 'conversation',
                'model': 'orchestrator',
                'action': 'chat',
                'result': response
            }
        else:
            return {'success': False, 'error': f"Unknown orchestrator action: {action}"}
    
    def _strip_thinking_tokens(self, text: str) -> str:
        """
        Strip thinking/reasoning tokens from model output.
        
        Some models (like GLM-4) include internal reasoning with <think> tags or 
        output their chain-of-thought before the actual response. This method
        extracts only the actual response.
        """
        import re
        
        if not text:
            return text
        
        # Strip <think>...</think> blocks (GLM-4 style)
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        
        # Strip [THINK]...[/THINK] blocks
        text = re.sub(r'\[THINK\].*?\[/THINK\]', '', text, flags=re.DOTALL | re.IGNORECASE)
        
        # Strip thinking patterns like "Okay, the user..." or "Let me think..."
        # Only if they appear at the start of a continuation after the actual response
        lines = text.split('\n')
        filtered_lines = []
        found_response = False
        
        for line in lines:
            stripped = line.strip()
            # Skip empty lines at the start
            if not stripped and not found_response:
                continue
            
            # Check for thinking patterns that indicate internal reasoning
            thinking_patterns = [
                r'^Okay,\s+(the\s+user|so\s+)',
                r'^Let\s+me\s+(think|check|see)',
                r'^Wait,\s+',
                r'^Hmm,\s+',
                r'^So\s+the\s+(user|assistant)',
                r'^The\s+assistant\s+should',
                r'^I\s+(need|should|will)\s+',
            ]
            
            is_thinking = any(re.match(pattern, stripped, re.IGNORECASE) for pattern in thinking_patterns)
            
            if is_thinking and found_response:
                # Stop collecting after we hit thinking content following a response
                break
            elif not is_thinking:
                found_response = True
                filtered_lines.append(line)
        
        result = '\n'.join(filtered_lines).strip()
        
        # Fallback: if we stripped everything, return original (minus think tags)
        if not result:
            result = text.strip()
        
        return result
    
    def _generate_chat_response(self, query: str, parameters: Dict) -> str:
        """Generate conversational response using base model."""
        # Unload any adapter for chat
        current_adapter = self.adapter_manager.get_current_adapter()
        if current_adapter:
            self.adapter_manager.unload_adapter(current_adapter)
        
        # Simple chat prompt - be explicit about response format
        prompt = f"You are a helpful AI assistant. Respond concisely and politely. Only output your response, no internal reasoning.\n\nUser: {query}\n\nAssistant:"
        
        result = self.runtime.infer(
            prompt=prompt,
            max_tokens=96,
            temperature=0.7,
            top_p=0.9
        )
        
        raw_text = result.get('text', "I'm sorry, I couldn't generate a response.")
        
        # Post-process to strip thinking tokens
        return self._strip_thinking_tokens(raw_text)
    
    # Preserved methods for backward compatibility
    def load_orchestrator_model(self):
        """Load orchestrator model (backward compatibility)."""
        # In new system, base model is already loaded
        logger.info("Base model already loaded (adapter system)")
    
    def unload_orchestrator_model(self):
        """Unload orchestrator model (backward compatibility)."""
        self.runtime.unload_model()
    
    def unload_all_models(self):
        """Unload all models (backward compatibility)."""
        self.runtime.unload_model()
        logger.info("All models unloaded")
