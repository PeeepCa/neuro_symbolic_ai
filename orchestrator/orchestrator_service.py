"""
Refactored orchestrator service using adapter-based architecture.

Integrates:
- Unified runtime (llama.cpp/vLLM)
- Adapter management
- Reasoning-based adapter selection
- Backward compatibility with existing API
"""

import logging
import re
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
        
        # Track active files (Context Window)
        self.last_active_path = None
        self.last_active_image_path = None # [NEW] Persist image path across turns
        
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
    
    def _check_direct_execution(self, query: str) -> Optional[Dict]:
        """
        Zero-Shot Direct Routing - Bypass LLM Router for simple tool calls.
        
        Uses regex patterns from direct_execution config to immediately execute
        tools without any LLM inference, making simple queries ultra-fast.
        
        Args:
            query: User's query
            
        Returns:
            Formatted response dict if match found, None otherwise
        """
        direct_rules = self.routing_rules.get('direct_execution', [])
        
        for rule in direct_rules:
            pattern = rule.get('pattern')
            if pattern and re.search(pattern, query, re.IGNORECASE):
                tool_name = rule.get('tool')
                response_template = rule.get('response_template', '{result}')
                
                logger.info(f"Zero-Shot Direct Routing: Matched '{rule.get('name')}' -> {tool_name}")
                
                try:
                    # Get parameters from rule config (some tools need them)
                    params = rule.get('params', {})
                    
                    # Execute tool directly via MCP server (no LLM involved)
                    result = self.mcp_server.call_tool(tool_name, **params)
                    
                    # Format result using template
                    if isinstance(result, (list, tuple)):
                        result_str = '\n'.join(str(item) for item in result)
                    elif isinstance(result, dict):
                        result_str = str(result)
                    else:
                        result_str = str(result)
                    
                    formatted_response = response_template.format(result=result_str)
                    
                    return {
                        'success': True,
                        'intent': 'direct_execution',
                        'model': 'none',  # No LLM used
                        'action': tool_name,
                        'result': formatted_response,
                        'direct_route': True,
                        'matched_rule': rule.get('name')
                    }
                    
                except Exception as e:
                    logger.error(f"Direct execution failed for {tool_name}: {e}")
                    return {
                        'success': False,
                        'intent': 'direct_execution',
                        'error': str(e),
                        'matched_rule': rule.get('name')
                    }
        
        return None
    
    def _check_dynamic_tool_rules(self, query: str, extracted_path: Optional[str] = None, image_path: Optional[str] = None) -> Optional[Dict]:
        """Check against dynamic MCP tool rules from YAML."""
        rules = self.routing_rules.get('mcp_tool_rules', [])
        query_lower = query.lower()
        
        for rule in rules:
            triggers = rule.get('triggers', [])
            # Also support legacy 'trigger' and 'examples' format if mixed
            if not triggers and rule.get('examples'):
                triggers = rule.get('examples')
                
            # Check if any trigger matches (Flexible word matching)
            matched_trigger = None
            query_words = set(query_lower.split())
            
            for t in triggers:
                trigger_words = set(t.lower().split())
                if trigger_words.issubset(query_words):
                    matched_trigger = t
                    break
            
            if matched_trigger:
                # Construct routing decision
                params = rule.get('parameters', {}).copy()
                
                # Special handling for file path injection
                if extracted_path:
                    # Helper to check if any param expects a path
                    if 'path' in params:
                        params['path'] = extracted_path

                # Special handling for Image Path injection
                if image_path:
                    if 'image_path' in params:
                        params['image_path'] = image_path
                    elif 'face_image_path' in params:
                        params['face_image_path'] = image_path
                
                # Special handling for Query/Content extraction
                # If the rule has a parameter named 'query' or 'content_search' defined as null or specific placeholder,
                # we attempt to extract the text following the trigger.
                for param_key in ['query', 'content_search', 'q']:
                    if param_key in params:
                        val = None
                        # Strategy 1: exact substring split (most accurate if applicable)
                        if matched_trigger in query_lower:
                             parts = query_lower.split(matched_trigger)
                             if len(parts) > 1:
                                 val = parts[1].strip()
                        
                        # Strategy 2: Remove trigger words (fallback for non-contiguous)
                        if not val:
                             val = query_lower
                             for word in matched_trigger.split():
                                 val = val.replace(word, " ")
                             val = " ".join(val.split()) # normalize spaces
                        
                        if val:
                            params[param_key] = val
                        elif params[param_key] is None:
                            params[param_key] = "all" # Default if empty
                
                return {
                    'intent': 'tool_use',
                    'matched_rule': rule,  # Include full rule for output formatting
                    'routing_decision': {
                        'model': rule.get('model'),
                        'action': rule.get('action'),
                        'parameters': params
                    }
                }
        return None

    def _check_multi_step_rules(self, query: str) -> Optional[Dict]:
        """
        Check against multi-step patterns from YAML.
        Prioritized to handle complex intents like "read and summarize".
        """
        import re
        patterns = self.routing_rules.get('multi_step_patterns', [])
        
        for rule in patterns:
            pattern = rule.get('pattern')
            if pattern and re.search(pattern, query, re.IGNORECASE):
                # Matched multi-step rule!
                steps = rule.get('steps', [])
                
                # Inject current file path into steps if they need it (e.g. read_file)
                # This ensures the 'file' part of "summarize file X" is handled
                path = self.last_active_path
                extracted_path = self._extract_path(query)
                if extracted_path: 
                    path = extracted_path
                
                processed_steps = []
                for step in steps:
                    s = step.copy()
                    # Auto-inject path for file tools if missing
                    if s.get('model') == 'file_tools' and s.get('action') == 'read_file':
                        if 'parameters' not in s: s['parameters'] = {}
                        if not s['parameters'].get('path') and path:
                            s['parameters']['path'] = path
                    
                    processed_steps.append(s)

                logger.info(f"Matched multi-step rule: {rule.get('name')}")
                return {
                    'intent': 'multi_step',
                    'multi_step': True,
                    'steps': processed_steps,
                    'matched_rule': rule.get('name')
                }
        return None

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

        # [NEW] Extract Image Upload Path from frontend metadata
        image_path = None
        import re
        # Frontend adds "[Image Uploaded: /path/to/file]"
        upload_match = re.search(r'\[Image Uploaded: (.*?)\]', user_query)
        if upload_match:
            image_path = upload_match.group(1).strip()
            self.last_active_image_path = image_path
            logger.info(f"DEBUG: Extracted image_path: {image_path}")
        else:
             # Fallback: Use persistent path or search history
             if self.last_active_image_path:
                 image_path = self.last_active_image_path
                 logger.info(f"DEBUG: Using persisted image_path: {image_path}")
             elif context and 'history' in context:
                 # Search history in reverse
                 for item in reversed(context['history']):
                     content = item.get('content', '') or item.get('message', '')
                     hist_match = re.search(r'\[Image Uploaded: (.*?)\]', content)
                     if hist_match:
                         image_path = hist_match.group(1).strip()
                         self.last_active_image_path = image_path
                         logger.info(f"DEBUG: Recovered image_path from history: {image_path}")
                         break
             
             if not image_path:
                 logger.info(f"DEBUG: No image path extracted from user_query: {user_query[:50]}...")
        
        # [NEW] Multi-Step Rule Check (Highest Priority for complex intents)
        # Check this BEFORE dynamic tool rules so "summarize file" isn't caught by "read file"
        multi_step_routing = self._check_multi_step_rules(user_query)
        if multi_step_routing:
             return multi_step_routing

        # [NEW] Dynamic Rule Check (Prioritize YAML rules)
        # Pass both conventional path and image_path
        dynamic_routing = self._check_dynamic_tool_rules(user_query, path, image_path)
        if dynamic_routing:
            return dynamic_routing
        
        if not path and context and 'history' in context:
            for item in reversed(context['history']):
                hist_query = item.get('query', '')
                hist_path = self._extract_path(hist_query)
                if hist_path:
                    self.last_active_path = hist_path
                    break
        
        # PRIORITY: Check for file/tool operations FIRST before adapter selection
        # This ensures "read file X and summarize" triggers file reading, not just summary adapter
        query_lower = user_query.lower()
        # Note: Dynamic rule check already done above (lines 351-353)

        # [LEGACY] Fallback to hardcoded checks
        if self._requires_tool_use(query_lower, path):
            return self._fallback_routing(user_query)
        
        # Use adapter selector for intelligent routing
        selection = self.adapter_selector.select_adapter(user_query, context)
        
        # Map adapter selection to routing decision format
        if selection is None:
            logger.error("adapter_selector.select_adapter returned None!")
            selection = {'adapter': None, 'confidence': 0.0}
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
                'reader': 'read_content',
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
            routing = self._fallback_routing(user_query)
            logger.info(f"Fallback routing decision: model={routing.get('routing_decision', {}).get('model')}, action={routing.get('routing_decision', {}).get('action')}")
            return routing
    
    def _get_action_for_adapter(self, adapter_name: str) -> str:
        """Get default action for adapter."""
        action_map = {
            'summary': 'summarize',
            'code': 'generate',
            'math': 'solve',
            'ocr': 'extract_text',
            'vision': 'classify',
            'knowledge': 'answer',
            'reader': 'analyze',
        }
        return action_map.get(adapter_name, 'process')
    
    def _fallback_routing(self, user_query: str) -> Dict:
        """Fallback routing based on keyword matching (preserved)."""
        query_lower = user_query.lower()
        logger.info(f"DEBUG _fallback_routing: query_lower={query_lower[:80]}...")
        

        

        
        # Greetings/conversation
        if any(word in query_lower for word in ['hi', 'hello', 'hey', 'greetings']):
            return {
                'intent': 'greeting',
                'routing_decision': {
                    'model': 'orchestrator',
                    'action': 'chat',
                    'parameters': {}
                }
            }
        
        # Default to general chat or RAG based on config
        else:
            # Check fallback configuration for RAG
            fallback_config = self.routing_rules.get('fallback', {})
            use_kb = fallback_config.get('use_knowledge_base', False)
            
            if use_kb:
                return {
                    'intent': 'answer_question',
                    'adapter': 'knowledge',  # Triggers RAG context injection
                    'confidence': 0.4,       # Low confidence but explicit fallback
                    'routing_decision': {
                        'model': 'knowledge',
                        'action': 'answer',
                        'parameters': {}
                    }
                }
            
            return {
                'intent': 'conversation',
                'routing_decision': {
                    'model': 'orchestrator',
                    'action': 'chat',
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
    
    def _format_tool_output(self, result: Any, rule: Optional[Dict]) -> str:
        """
        Format tool output based on YAML-defined output_format rules.
        
        Args:
            result: The raw result from the tool execution
            rule: The matched YAML rule containing output_format config
            
        Returns:
            Formatted string for display
        """
        if not rule or 'output_format' not in rule:
            # Default formatting
            return f"Tool executed successfully:\n{result}"
        
        fmt = rule['output_format']
        fmt_type = fmt.get('type', 'template')
        
        try:
            # Simple template formatting
            if 'template' in fmt and fmt_type == 'template':
                return fmt['template'].format(result=result)
            
            # List formatting
            if fmt_type == 'list':
                if not result or (isinstance(result, (list, tuple)) and len(result) == 0):
                    return fmt.get('empty_message', 'No results.')
                
                items = result if isinstance(result, (list, tuple)) else [result]
                header = fmt.get('header', '').format(count=len(items))
                item_template = fmt.get('item_template', '- {item}')
                
                lines = [header] if header else []
                for item in items:
                    if isinstance(item, dict):
                        # Format using dict keys
                        try:
                            lines.append(item_template.format(**item))
                        except KeyError:
                            lines.append(item_template.format(item=str(item)))
                    else:
                        lines.append(item_template.format(item=str(item)))
                
                return '\n'.join(lines)
            
            # Dict formatting (extract specific key)
            if fmt_type == 'dict':
                key = fmt.get('key')
                header = fmt.get('header', '')
                fallback_template = fmt.get('fallback_template', '{result}')
                
                if isinstance(result, dict):
                    if key and key in result:
                        value = result[key]
                        if isinstance(value, str) and len(value) > 20:
                            # Use the extracted value directly
                            return header + value
                    # Use fallback template with all dict keys available
                    try:
                        return fallback_template.format(**result, result=result)
                    except (KeyError, TypeError):
                        return fallback_template.format(result=str(result))
                else:
                    return fallback_template.format(result=str(result))
            
            # Default: use template or stringify
            if 'template' in fmt:
                return fmt['template'].format(result=result)
            return str(result)
            
        except Exception as e:
            logger.warning(f"Error formatting tool output: {e}")
            return f"Tool executed successfully:\n{result}"
    
    def _requires_tool_use(self, query_lower: str, path: Optional[str]) -> bool:
        """
        Check if query requires tool use before adapter selection.
        
        This ensures file operations, time queries, etc. are handled 
        before the adapter selector tries to route to an adapter.
        
        Args:
            query_lower: Lowercased user query
            path: Extracted file path (if any)
            
        Returns:
            True if query requires tool use
        """
        # Obsolete tool checks removed - relying on dynamic YAML rules
        
        
        # Greetings (simple, don't need adapter)
        if any(word in query_lower for word in ['hi', 'hello', 'hey', 'greetings']) and len(query_lower.split()) < 5:
            return True
        
        return False
    
    def execute(self, user_query: str, context: Optional[Dict] = None) -> Dict:
        """
        Execute user request end-to-end.
        
        Args:
            user_query: User's query
            context: Optional context
            
        Returns:
            Execution result
        """
        # [ZERO-SHOT] Check for direct execution first (bypasses LLM Router)
        direct_result = self._check_direct_execution(user_query)
        if direct_result is not None:
            return direct_result
        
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
        parameters = decision.get('parameters', {}).copy() # Copy to avoid mutating original dict
        
        logger.info(f"DEBUG _execute_single_step: model={model_name}, action={action}, params={parameters}")
        
        # Propagate flags from context to parameters
        if context and context.get('show_thoughts'):
            parameters['show_thoughts'] = True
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
            
            # Generic MCP tool execution (all tools go through mcp_server)
            # This replaces hardcoded file_tools, time_tools, optician_tools checks
            if routing.get('intent') == 'tool_use' and action:
                result = self.mcp_server.call_tool(action, **parameters)
                return {
                    'success': True,
                    'intent': routing.get('intent'),
                    'model': model_name,
                    'action': action,
                    'result': result,
                    'matched_rule': routing.get('matched_rule')  # Pass rule for output formatting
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
                    # Reflexion loop for code generation (self-correction)
                    if adapter_name == 'code':
                        max_retries = 3
                        current_query = user_query
                        last_error = None
                        
                        for attempt in range(max_retries):
                            raw_result = self._execute_with_adapter(adapter_name, action, current_query, parameters, context)
                            
                            if isinstance(raw_result, tuple):
                                content, thought = raw_result
                            else:
                                content, thought = raw_result, None
                            
                            # Extract code block from response
                            code_block = self._extract_code_block(content)
                            
                            if code_block:
                                # Validate code using compile()
                                is_valid, error_msg = self._validate_code_syntax(code_block)
                                
                                if is_valid:
                                    logger.info(f"Code generation succeeded on attempt {attempt + 1}")
                                    break
                                else:
                                    # Syntax error - prepare retry with error feedback
                                    last_error = error_msg
                                    current_query = f"{user_query}\n\nYour previous code had a syntax error: {error_msg}\nFix it and provide corrected code."
                                    logger.warning(f"Code syntax error on attempt {attempt + 1}: {error_msg}")
                                    
                                    if attempt == max_retries - 1:
                                        logger.error(f"Code generation failed after {max_retries} attempts")
                            else:
                                # No code block found, return as-is
                                break
                        
                        return {
                            'success': True,
                            'intent': routing.get('intent'),
                            'model': adapter_name,
                            'adapter': adapter_name,
                            'action': action,
                            'result': content,
                            'thought': thought,
                            'reflexion_attempts': attempt + 1 if 'attempt' in dir() else 1
                        }

                    # Execute with adapter (standard)
                    raw_result = self._execute_with_adapter(adapter_name, action, user_query, parameters, context)
                    
                    if isinstance(raw_result, tuple):
                        content, thought = raw_result
                    else:
                        content, thought = raw_result, None

                    return {
                        'success': True,
                        'intent': routing.get('intent'),
                        'model': adapter_name,
                        'adapter': adapter_name,
                        'action': action,
                        'result': content,
                        'thought': thought
                    }
                else:
                    # Adapter not available - fall back to base model
                    logger.warning(f"Adapter '{adapter_name}' not available, using base model")
                    raw_result = self._execute_with_base_model(adapter_name, action, user_query, parameters, context)
                    
                    if isinstance(raw_result, tuple):
                        content, thought = raw_result
                    else:
                        content, thought = raw_result, None

                    return {
                        'success': True,
                        'intent': routing.get('intent'),
                        'model': 'base_model',
                        'adapter': None,
                        'action': action,
                        'result': content,
                        'thought': thought,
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
    
    def execute_stream(self, user_query: str, context: Optional[Dict] = None):
        """
        Execute user request with streaming response.
        
        Yields:
            Dict chunks with 'token' and/or 'done' keys
        """
        try:
            # [ZERO-SHOT] Check for direct execution first (bypasses LLM Router)
            direct_result = self._check_direct_execution(user_query)
            if direct_result is not None:
                if direct_result.get('success'):
                    yield {'token': direct_result.get('result', '')}
                else:
                    yield {'token': f"Error: {direct_result.get('error', 'Unknown error')}"}
                yield {'done': True, 'model': 'direct', 'direct_route': True}
                return
            
            # 1. Check routing first to see if tool use is required
            # Note: Streaming usually bypasses complex reasoning, but we need simple tool triggers
            routing = self.route_request(user_query, context)
            
            logger.info(f"DEBUG execute_stream: routing={routing}")
            
            if routing is None:
                logger.error("route_request returned None!")
                yield {'token': 'Error: Internal routing failure'}
                yield {'done': True, 'model': 'error'}
                return
            
            if routing.get('intent') == 'tool_use':
                # Execute tool synchronously
                # Yield "Thinking..." token?
                yield {'token': 'Processing request... '}
                
                result = self._execute_single_step(routing, user_query, context)
                
                # Format result as text for the stream
                output_text = ""
                if result and result.get('success'):
                    tool_res = result.get('result')
                    matched_rule = result.get('matched_rule') or routing.get('matched_rule')
                    
                    # Use generic YAML-driven formatter
                    output_text = self._format_tool_output(tool_res, matched_rule)
                elif result:
                    output_text = f"Error executing tool: {result.get('error', 'Unknown error')}"
                else:
                    output_text = "Error: Tool returned no result"
                
                # Yield the response
                yield {'token': output_text}
                yield {'done': True, 'model': 'tool'}
                return

            # 2. ALWAYS check knowledge base for relevant context (RAG)
            # This ensures RAG works regardless of which adapter is selected
            kb_context = ""
            try:
                # Check if KB has any content
                kb_stats = self.knowledge_base.get_stats()
                has_kb_content = kb_stats.get('total_vectors', 0) > 0
                
                if has_kb_content:
                    logger.info(f"DEBUG RAG: KB has {kb_stats.get('total_vectors')} vectors, searching...")
                    kb_results = self.knowledge_base.search(user_query, top_k=5)
                    logger.info(f"DEBUG RAG: kb_results count={len(kb_results) if kb_results else 0}")
                    
                    if kb_results:
                        context_texts = []
                        for r in kb_results:
                            text = r.get('text', '')
                            score = r.get('score', 0)
                            logger.info(f"DEBUG RAG: result score={score:.3f}, text_len={len(text)}")
                            # Score is similarity (0-1), higher is better
                            if score > 0.3 and text:
                                context_texts.append(text)
                        
                        if context_texts:
                            kb_context = "\n\n---\n\n".join(context_texts)
                            logger.info(f"RAG Stream: Injected {len(context_texts)} context chunks")
                        else:
                            logger.info("RAG Stream: Results found but scores too low (< 0.3)")
                else:
                    logger.info("DEBUG RAG: KB is empty, skipping search")
            except Exception as e:
                logger.warning(f"RAG context retrieval failed in stream: {e}")

            # 3. Normal Chat Streaming
            system_msg = "You are a helpful conversational assistant."
            show_thoughts = context.get('show_thoughts', False) if context else False
            
            # Gentle reminder is better than strict enforcement for R1 models,
            # BUT a one-shot example works best to prevent "Planning Ghosts"
            system_msg += """ You are a reasoning model. You must perform all thinking and planning INSIDE <think> tags.
Do not output planning steps like "1. First..." outside of <think> tags.

Example format:
<think>
1. Analyze the user request...
2. Check the context...
</think>
[Your final direct answer here]
"""
                
            messages = [{"role": "system", "content": system_msg}]
            
            # Include conversation history
            if context and 'history' in context:
                for item in context['history']:
                    role = item.get('role', 'user')
                    content = item.get('content', '')
                    if role in ['user', 'assistant'] and content:
                        messages.append({"role": role, "content": content})
            
            # Build user message with RAG context if available
            if kb_context:
                user_content = f"""I have access to the file content. Use the following text chunks from the document to answer the question.
DO NOT say you cannot read the file. The text is right here.

[DOCUMENT CONTENT START]
{kb_context}
[DOCUMENT CONTENT END]

Question: {user_query}
"""
            else:
                user_content = user_query
            
            messages.append({"role": "user", "content": user_content})
            
            # Yield model info early for UI (ECO indicator)
            yield {'model_info': {'name': 'main'}}
            
            max_tokens = 512
            if show_thoughts:
                max_tokens = 1024
            
            # Stream from runtime with filtering
            buffer = ""
            in_thought = False
            
            stream_iterator = self.runtime.chat_stream(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.7,
                top_p=0.9
            )
            
            for chunk in stream_iterator:
                # If specifically asked to show thoughts, pass everything through
                if show_thoughts:
                    yield chunk
                    continue
                
                # Logic to HIDE thoughts (handle both <think> and [think])
                if 'token' in chunk:
                    token = chunk['token']
                    buffer += token
                    
                    # Process buffer
                    while True:
                        if not in_thought:
                            # Check for start tags
                            start_tag = None
                            start_idx = -1
                            
                            # Check both formats
                            ct_idx = buffer.find('<think>')
                            sq_idx = buffer.find('[think]')
                            
                            if ct_idx != -1:
                                start_idx = ct_idx
                                start_tag = '<think>'
                            elif sq_idx != -1:
                                start_idx = sq_idx
                                start_tag = '[think]'
                            
                            if start_idx != -1:
                                if start_idx > 0:
                                    yield {'token': buffer[:start_idx]}
                                in_thought = True
                                buffer = buffer[start_idx + len(start_tag):]
                                continue
                            
                            # Check for partial tag start
                            partial = False
                            # Check specific partials for both styles
                            max_check = 7 # len('[think]') is 7
                            for i in range(1, max_check + 1):
                                if buffer.endswith('<think>'[:i]) or buffer.endswith('[think]'[:i]):
                                    partial = True
                                    break
                            
                            if partial:
                                break
                            
                            # Safe to emit
                            yield {'token': buffer}
                            buffer = ""
                            break
                        
                        else: # In thought
                            # Look for end tags
                            end_idx = -1
                            end_len = 0
                            
                            ct_end = buffer.find('</think>')
                            sq_end = buffer.find('[/think]') # Assumption for square bracket close
                            sq_end_short = buffer.find(']') # Sometimes just closes with ]
                            
                            if ct_end != -1:
                                end_idx = ct_end
                                end_len = 8
                            elif sq_end != -1:
                                end_idx = sq_end
                                end_len = 8
                            # Only accept ] if we are sure we opened with [ - but simple heuristic is safer
                            
                            if end_idx != -1:
                                in_thought = False
                                buffer = buffer[end_idx + end_len:]
                                continue
                            
                            # Check for partial end tag
                            partial = False
                            for i in range(1, 9):
                                if buffer.endswith('</think>'[:i]) or buffer.endswith('[/think]'[:i]):
                                    partial = True
                                    break
                            
                            if partial:
                                break
                            
                            buffer = "" # Discard thought content
                            break
            
            # Flush remaining buffer
            if buffer and not in_thought and not show_thoughts:
                yield {'token': buffer}
            
            # Flush remaining buffer if not in thought
            if buffer and not in_thought and not show_thoughts:
                yield {'token': buffer}
            
            # Signal completion
            yield {'done': True, 'model': 'main'}
            
        except Exception as e:
            logger.error(f"Streaming execution error: {e}")
            yield {'error': str(e)}
    
    def _execute_with_adapter(
        self,
        adapter_name: str,
        action: str,
        query: str,
        parameters: Dict,
        context: Optional[Dict]
    ) -> tuple[str, Optional[str]]:
        """Execute action using loaded adapter. Returns (content, thought)."""
        # Build prompt based on adapter type and action
        prompt_content = self._build_adapter_prompt(adapter_name, action, query, parameters, context)
        
        # Adjust tokens for reasoning
        max_tokens = parameters.get('max_tokens', 512)
        if parameters.get('show_thoughts'):
            max_tokens = max(max_tokens, 2048)
        
        # Build system message
        system_msg = "You are a helpful AI assistant. Answer concisely and accurately."
        if parameters.get('show_thoughts'):
            system_msg += " Explain your reasoning in <think> tags."
            
        messages = [
            {"role": "system", "content": system_msg},
        ]
        
        # Include conversation history if provided
        if context and 'history' in context:
            for item in context['history']:
                role = item.get('role', 'user')
                content = item.get('content', '')
                if role in ['user', 'assistant'] and content:
                    messages.append({"role": role, "content": content})
        
        # Add current user message
        messages.append({"role": "user", "content": prompt_content})
            
        # Run chat inference with full messages
        result = self.runtime.chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=parameters.get('temperature', 0.7),
            top_p=parameters.get('top_p', 0.9)
        )
        
        raw_text = result.get('text', '')
        
        # Extract thoughts
        return self._extract_thoughts(raw_text)
    
    def _build_adapter_prompt(
        self,
        adapter_name: str,
        action: str,
        query: str,
        parameters: Dict,
        context: Optional[Dict]
    ) -> str:
        """Build prompt for adapter based on action."""
        # Inject reasoning instruction
        reasoning_instruction = ""
        if True: # Always enforce tags
            reasoning_instruction = "\nIMPORTANT: You MUST start your response with <think> and enclose your reasoning in <think> tags. Then, provide your final answer clearly."
        
        # Handle summary/extractor/reader with content (for multi-step file analysis)
        if adapter_name in ['summary', 'extractor', 'reader'] and action in ['summarize', 'analyze', 'explain']:
            content = parameters.get('content', '')
            if content:
                return f"""Summarize this document in your own words. Write a brief, readable summary.

Your summary should include:
- What this project does (1-2 sentences)
- Main features (simple bullet list, emojis welcome)
- How to get started (brief steps)

RULES:
- Write in your OWN words - summarize, don't copy
- If you create diagrams, make them simple and original (don't copy existing ones)
- Keep it short and readable
{reasoning_instruction}

Document to summarize:
{content}

Your summary:"""
            
        if adapter_name == 'summary':
            return f"Summarize the following text concisely:{reasoning_instruction}\n\n{query}\n\nSummary:"
        
        elif adapter_name == 'code':
            return f"Write clean, well-documented code for the following request:{reasoning_instruction}\n\n{query}\n\nCode:"
        
        elif adapter_name == 'math':
            return f"Solve the following mathematical problem step by step:{reasoning_instruction}\n\n{query}\n\nSolution:"
        
        elif adapter_name == 'knowledge':
            # Check for RAG context (from knowledge base search)
            kb_context = context.get('kb_context', '') if context else ''
            context_text = context.get('context', '') if context else ''
            
            # Combine RAG context with any provided context
            full_context = kb_context or context_text
            
            if full_context:
                return f"""Use the following context to answer the question. If the answer is in the context, use it. If not, you may answer from your general knowledge.
{reasoning_instruction}

Context:
{full_context}

Question: {query}

Answer:"""
            else:
                return f"Question: {query}{reasoning_instruction}\n\nAnswer:"
        elif adapter_name == 'reader':
             return f"Analyze the following content:{reasoning_instruction}\n\n{query}\n\nAnalysis:"
        
        else:
            return f"{query}{reasoning_instruction}"
    
    def _execute_with_base_model(
        self,
        intended_adapter: str,
        action: str,
        query: str,
        parameters: Dict,
        context: Optional[Dict]
    ) -> tuple[str, Optional[str]]:
        """Execute action using base model (fallback when adapter unavailable)."""
        # Build prompt for adapter based on action
        prompt_content = self._build_adapter_prompt(intended_adapter, action, query, parameters, context)
        
        # Construct chat messages
        system_msg = "You are a helpful AI assistant. Answer concisely and accurately."
        if parameters.get('show_thoughts'):
            system_msg += " Explain your reasoning in <think> tags."
            
        messages = [
            {"role": "system", "content": system_msg},
        ]
        
        # Include conversation history if provided
        if context and 'history' in context:
            for item in context['history']:
                role = item.get('role', 'user')
                content = item.get('content', '')
                if role in ['user', 'assistant'] and content:
                    messages.append({"role": role, "content": content})
        
        # Add current user message
        messages.append({"role": "user", "content": prompt_content})
        
        # Run inference with chat templating
        max_tokens = parameters.get('max_tokens', 512)
        if parameters.get('show_thoughts'):
            max_tokens = max(max_tokens, 1024)
            
        result = self.runtime.chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=parameters.get('temperature', 0.7),
            top_p=parameters.get('top_p', 0.9)
        )
        
        raw_text = result.get('text', '')
        
        # Extract thoughts
        return self._extract_thoughts(raw_text)
    
    def _execute_multi_step(self, routing: Dict, user_query: str, context: Optional[Dict]) -> Dict:
        """Execute multi-step request (preserved)."""
        steps = routing.get('steps', [])
        results = []
        step_context = context.copy() if context else {}
        
        for step in steps:
            model_name = step.get('model')
            action = step.get('action')
            parameters = step.get('parameters', {}).copy()
            
            # Pass previous step results as context for subsequent steps
            # Pass previous step results as context for subsequent steps
            use_context = step.get('parameters', {}).get('use_context')
            
            # Implicit context for summary/analysis steps if previous result exists
            if results and (use_context or action in ['summarize', 'explain', 'analyze']):
                # Get the result from the previous step
                prev_result = results[-1].get('result', '')
                step_context['previous_step_result'] = prev_result
                
                # For summarization tasks, include the content in the query
                if action in ['summarize', 'explain', 'analyze']:
                    # Truncate content to fit within context window (leave room for prompt)
                    # Approximate: 4 chars per token, 2048 context, 300 tokens for prompt/output
                    max_content_chars = (2048 - 500) * 4  # ~6000 chars
                    if len(prev_result) > max_content_chars:
                        prev_result = prev_result[:max_content_chars] + "\n\n[... content truncated for length ...]"
                    
                    # Auto-inject content parameter
                    parameters['content'] = prev_result
                    logger.info(f"Auto-injected {len(prev_result)} chars context into {action}")
            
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
                
                result = self._execute_single_step(step_routing, user_query, step_context)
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
        
        # Return the last step's result as the main result
        final_result = results[-1].get('result') if results else None
        
        return {
            'success': True,
            'intent': routing.get('intent'),
            'multi_step': True,
            'result': final_result,  # Main result for display
            'results': results  # All step results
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
            raw_result = self._generate_chat_response(query, parameters)
            
            # Handle tuple return from _generate_chat_response
            if isinstance(raw_result, tuple):
                content, thought = raw_result
            else:
                content, thought = raw_result, None
            
            return {
                'success': True,
                'intent': 'conversation',
                'model': 'orchestrator',
                'action': 'chat',
                'result': content,
                'thought': thought
            }
        else:
            return {'success': False, 'error': f"Unknown orchestrator action: {action}"}
    
    def _extract_thoughts(self, text: str) -> tuple[str, Optional[str]]:
        """
        Extract thinking/reasoning from model output.
        Returns: (cleaned_content, thought_content)
        """
        import re
        
        if not text:
            return text, None
        
        thought = None
        
        # 1. Check for explicit <think> tags (GLM-4 / reasoning style)
        think_match = re.search(r'<think>(.*?)</think>', text, flags=re.DOTALL)
        if think_match:
            thought = think_match.group(1).strip()
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        
        # 2. Check for [THINK] tags (Reference implementation style)
        elif '[THINK]' in text:
            think_match = re.search(r'\[THINK\](.*?)\[/THINK\]', text, flags=re.DOTALL | re.IGNORECASE)
            if think_match:
                thought = think_match.group(1).strip()
                text = re.sub(r'\[THINK\].*?\[/THINK\]', '', text, flags=re.DOTALL | re.IGNORECASE)
        
        # 3. Fallback: Check for common thinking patterns at start
        # This is riskier as it might catch real text, so we only do it if the user enabled explicit reasoning
        # ... logic preserved from _strip_thinking_tokens but capturing the thought ...
        # For now, let's stick to explicit tags to be robust. 
        # The old method aggressively stripped patterns. Let's keep a cleanup pass.
        
        # Cleanup any residual thinking patterns from the content
        cleaned_text = self._strip_thinking_patterns(text)
        
        return cleaned_text.strip(), thought

    def _strip_thinking_patterns(self, text: str) -> str:
        """Helper to strip conversational thinking fillers."""
        import re
        lines = text.split('\n')
        filtered_lines = []
        found_response = False
        
        for line in lines:
            stripped = line.strip()
            if not stripped and not found_response:
                continue
            
            thinking_patterns = [
                r'^Okay,\s+(the\s+user|so\s+)',
                r'^Let\s+me\s+(think|check|see)',
                r'^Wait,\s+',
                r'^Hmm,\s+',
                r'^So\s+the\s+(user|assistant)',
                r'^Alright,\s+so\s+',
            ]
            
            is_thinking = any(re.match(pattern, stripped, re.IGNORECASE) for pattern in thinking_patterns)
            
            if is_thinking and found_response:
                break
            elif not is_thinking:
                found_response = True
                filtered_lines.append(line)
        
        return '\n'.join(filtered_lines).strip() or text.strip()

    def _extract_code_block(self, content: str) -> Optional[str]:
        """
        Extract Python code block from LLM response.
        
        Args:
            content: LLM response text
            
        Returns:
            Extracted code string, or None if no code block found
        """
        import re
        
        if not content:
            return None
        
        # Try to find fenced code block (```python ... ``` or ``` ... ```)
        code_match = re.search(r'```(?:python)?\s*\n(.*?)\n```', content, flags=re.DOTALL)
        if code_match:
            return code_match.group(1).strip()
        
        # Fallback: look for indented code after "Code:" or similar markers
        code_marker_match = re.search(r'(?:Code|Solution|Output):\s*\n((?:[ \t]+.+\n?)+)', content, flags=re.IGNORECASE)
        if code_marker_match:
            return code_marker_match.group(1).strip()
        
        return None

    def _validate_code_syntax(self, code: str) -> tuple[bool, Optional[str]]:
        """
        Validate Python code syntax using compile().
        
        Args:
            code: Python code string to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not code:
            return True, None
        
        try:
            compile(code, '<string>', 'exec')
            return True, None
        except SyntaxError as e:
            error_msg = f"{e.msg} at line {e.lineno}"
            if e.text:
                error_msg += f": {e.text.strip()}"
            return False, error_msg
        except Exception as e:
            return False, str(e)

    def read_document_with_adapter(
        self,
        document_text: str,
        query: str,
        timeout_seconds: float = 60.0
    ) -> Dict:
        """
        Use the reader adapter to process a document directly.
        
        Args:
            document_text: Full document text
            query: User's question about the document
            timeout_seconds: Maximum time allowed for processing
            
        Returns:
            Dict with 'success', 'response', 'adapter_used', 'timed_out'
        """
        import time
        
        start_time = time.time()
        
        try:
            # Try to load the reader adapter
            adapter_loaded = self.adapter_manager.load_adapter('reader')
            
            if not adapter_loaded:
                logger.warning("Reader adapter not available, falling back to main adapter")
                adapter_loaded = self.adapter_manager.load_adapter('main')
            
            adapter_name = 'reader' if adapter_loaded else 'main'
            
            # Build prompt for document reading
            if query:
                prompt = f"""Read the following document and answer the user's question.

DOCUMENT:
{document_text}

USER QUESTION: {query}

ANSWER:"""
            else:
                prompt = f"""Read and summarize the following document. Provided a clear, concise summary.

DOCUMENT:
{document_text}

SUMMARY:"""
            
            # Check timeout before inference
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                return {
                    'success': False,
                    'response': None,
                    'adapter_used': None,
                    'timed_out': True,
                    'error': f'Timeout before inference (document too large)'
                }
            
            # Build messages
            messages = [
                {"role": "system", "content": "You are a helpful document reader. Answer questions about documents accurately and concisely."},
                {"role": "user", "content": prompt}
            ]
            
            # Run inference with the reader adapter
            # Use max_tokens from adapter config if available, otherwise default to 4096 (larger for reader)
            adapter_info = self.adapter_manager.get_adapter_info(adapter_name)
            max_tokens = 4096
            if adapter_info:
                max_tokens = adapter_info.get('max_tokens', 4096)
            
            result = self.runtime.chat(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.5,  # Lower temperature for factual reading
                top_p=0.9
            )
            
            response_text = result.get('text', '')
            
            # Check if we timed out during inference (simple check, ideally stream with timeout)
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                 return {
                    'success': False,
                    'response': None,
                    'adapter_used': None,
                    'timed_out': True,
                    'processing_time': elapsed
                 }

            return {
                'success': True,
                'response': response_text,
                'adapter_used': adapter_name,
                'timed_out': False,
                'processing_time': elapsed
            }
            
        except Exception as e:
            logger.error(f"Error in read_document_with_adapter: {e}")
            return {
                'success': False,
                'response': None,
                'adapter_used': None,
                'timed_out': False,
                'error': str(e)
            }

    def _generate_chat_response(self, query: str, parameters: Dict) -> tuple[str, Optional[str]]:
        """Generate conversational response. Returns (content, thought)."""
        # Unload adapters
        current_adapter = self.adapter_manager.get_current_adapter()
        if current_adapter:
            self.adapter_manager.unload_adapter(current_adapter)
        
        # Build prompt - avoid overly restrictive instructions that cause refusals
        system_instruction = "You are a helpful, creative AI assistant. You can write stories, answer questions, and help with various tasks."
        if parameters.get('show_thoughts'):
            system_instruction += " You MUST strictly use <think> tags to explain your reasoning step-by-step before answering."
            
        prompt = f"{system_instruction}\n\nUser: {query}\n\nAssistant:"
        
        # Use higher max_tokens for creative writing (stories, essays, etc.)
        max_tokens = parameters.get('max_tokens', 2048)
        
        result = self.runtime.infer(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9
        )
        
        raw_text = result.get('text', "I'm sorry, I couldn't generate a response.")
        
        return self._extract_thoughts(raw_text)
    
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
