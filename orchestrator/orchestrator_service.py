"""Main orchestrator service for routing requests to specialist models."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Optional, Any
import yaml
import json
from pathlib import Path
from utils.logging import get_logger
from utils.memory_monitor import get_memory_monitor, log_memory
from utils.init_performance import clear_gpu_cache, optimize_model_for_inference

# Import all services
from model_services.summarizer_service import SummarizerService
from model_services.code_service import CodeService
from model_services.math_service import MathService
from model_services.extraction_service import ExtractionService
from model_services.ocr_service import OCRService
from model_services.vision_service import VisionService
from knowledge_base.ingest import DocumentIngestion
from mcp_server.server import MCPServer

logger = get_logger(__name__)


class OrchestratorService:
    """Main orchestrator for routing requests to specialist models."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the orchestrator service.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.model_config = self.config['models']['orchestrator']
        self.orch_config = self.config['orchestrator']
        self.device = self._get_device()
        
        # Load orchestrator LLM
        self.model = None
        self.tokenizer = None
        
        # Load system prompt
        self.system_prompt = self._load_system_prompt()
        
        # Load routing rules
        self.routing_rules = self._load_routing_rules()
        
        # Initialize specialist services (lazy loading)
        self.services = {}
        self.currently_loaded_service = None  # Track currently loaded service
        
        # Lazy loading configuration
        self.lazy_loading = self.orch_config.get('lazy_loading', False)
        self.auto_unload = self.orch_config.get('auto_unload', False)
        self.max_loaded_models = self.orch_config.get('max_loaded_models', 999)
        
        # Memory monitoring
        memory_threshold = self.orch_config.get('memory_threshold_mb', 6144)
        self.memory_monitor = get_memory_monitor(memory_threshold)
        self.log_memory = self.config.get('logging', {}).get('log_memory_usage', False)
        self.memory_log_interval = self.config.get('logging', {}).get('memory_log_interval', 10)
        self.operation_count = 0
        
        # Initialize knowledge base
        self.knowledge_base = DocumentIngestion(config_path)
        
        # Initialize MCP Server
        self.mcp_server = MCPServer(config_path)
        
        if self.log_memory:
            log_memory(self.device, "[Orchestrator Init] ")
        
        logger.info(f"OrchestratorService initialized (lazy_loading={self.lazy_loading}, auto_unload={self.auto_unload})")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_device(self) -> str:
        """Determine the appropriate device for model execution."""
        device_config = self.model_config.get('device', 'cpu')
        
        if device_config == 'mps' and torch.backends.mps.is_available():
            return 'mps'
        elif device_config == 'cuda' and torch.cuda.is_available():
            return 'cuda'
        else:
            return 'cpu'
    
    def _load_system_prompt(self) -> str:
        """Load the system prompt for orchestrator."""
        prompt_path = Path(self.orch_config['system_prompt'])
        with open(prompt_path, 'r') as f:
            return f.read()
    
    def _load_routing_rules(self) -> dict:
        """Load routing rules from YAML."""
        rules_path = Path(self.orch_config['routing_rules'])
        with open(rules_path, 'r') as f:
            return yaml.safe_load(f)
    
    def load_orchestrator_model(self) -> None:
        """Load the orchestrator LLM."""
        if self.model is not None:
            return
        
        try:
            import platform
            model_name = self.model_config['name']
            logger.info(f"Loading orchestrator model: {model_name}")
            
            if self.log_memory:
                log_memory(self.device, "[Before Load Orchestrator] ")
            
            # Check if quantization is enabled
            load_in_8bit = self.model_config.get('load_in_8bit', False)
            
            # Disable 8-bit quantization on macOS (no CUDA support)
            if load_in_8bit and platform.system() == 'Darwin':
                logger.warning("8-bit quantization requires CUDA and is not supported on macOS. Disabling quantization.")
                load_in_8bit = False
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            model_kwargs = {
                'trust_remote_code': True,
                'low_cpu_mem_usage': True
            }
            
            if load_in_8bit:
                model_kwargs['load_in_8bit'] = True
                logger.info("Loading model with 8-bit quantization")
            else:
                model_kwargs['torch_dtype'] = torch.float16 if self.device != 'cpu' else torch.float32
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **model_kwargs
            )
            
            if not load_in_8bit:
                self.model.to(self.device)
            
            # Optimize model for inference
            self.model = optimize_model_for_inference(self.model, self.device)
            
            # Clear GPU cache after loading
            clear_gpu_cache(self.device)
            
            if self.log_memory:
                log_memory(self.device, "[After Load Orchestrator] ")
            
            logger.info(f"Orchestrator model loaded on {self.device}")
        
        except Exception as e:
            logger.error(f"Failed to load orchestrator model: {e}")
            raise
    
    def _get_service(self, service_name: str) -> Any:
        """Get or create a specialist service."""
        # If service already exists and is loaded, return it
        if service_name in self.services:
            service = self.services[service_name]
            # Check if it's a real service object (not string wrapper)
            if service != 'file_tools_wrapper':
                self.currently_loaded_service = service_name
            return service
        
        # Auto-unload previous service if enabled
        if self.auto_unload and self.currently_loaded_service:
            self._unload_service(self.currently_loaded_service)
        
        # Lazy load services
        service_map = {
            'summarizer': SummarizerService,
            'coder': CodeService,
            'math': MathService,
            'extractor': ExtractionService,
            'ocr': OCRService,
            'vision': VisionService,
            'file_tools': 'file_tools_wrapper',  # Virtual service for file tools
        }
        
        if service_name in service_map:
            if service_map[service_name] == 'file_tools_wrapper':
                self.services[service_name] = 'file_tools_wrapper'
                return 'file_tools_wrapper'
            
            logger.info(f"Lazy loading service: {service_name}")
            if self.log_memory:
                log_memory(self.device, f"[Before Load {service_name}] ")
            
            self.services[service_name] = service_map[service_name]()
            self.currently_loaded_service = service_name
            
            if self.log_memory:
                log_memory(self.device, f"[After Load {service_name}] ")
            
            return self.services[service_name]
        
        return None
    
    def _unload_service(self, service_name: str) -> None:
        """Unload a specialist service from memory."""
        if service_name not in self.services:
            return
        
        service = self.services[service_name]
        
        # Skip if it's a wrapper
        if service == 'file_tools_wrapper':
            return
        
        try:
            logger.info(f"Unloading service: {service_name}")
            if self.log_memory:
                log_memory(self.device, f"[Before Unload {service_name}] ")
            
            # Call unload_model if available
            if hasattr(service, 'unload_model'):
                service.unload_model()
            
            # Remove from services dict
            del self.services[service_name]
            
            if self.currently_loaded_service == service_name:
                self.currently_loaded_service = None
            
            if self.log_memory:
                log_memory(self.device, f"[After Unload {service_name}] ")
            
            logger.info(f"Service {service_name} unloaded successfully")
        
        except Exception as e:
            logger.error(f"Error unloading service {service_name}: {e}")
    
    def unload_orchestrator_model(self) -> None:
        """Unload the orchestrator model from memory."""
        if self.model is not None:
            logger.info("Unloading orchestrator model")
            if self.log_memory:
                log_memory(self.device, "[Before Unload Orchestrator] ")
            
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            
            if self.device == 'cuda':
                torch.cuda.empty_cache()
            elif self.device == 'mps':
                torch.mps.empty_cache()
            
            if self.log_memory:
                log_memory(self.device, "[After Unload Orchestrator] ")
            
            logger.info("Orchestrator model unloaded from memory")
    
    def unload_all_models(self) -> None:
        """Unload all models from memory."""
        logger.info("Unloading all models")
        
        # Unload orchestrator
        self.unload_orchestrator_model()
        
        # Unload all services
        service_names = list(self.services.keys())
        for service_name in service_names:
            self._unload_service(service_name)
        
        logger.info("All models unloaded")

    
    def route_request(self, user_query: str, context: Optional[Dict] = None) -> Dict:
        """
        Route a user request to the appropriate model/tool.
        
        Args:
            user_query: User's query
            context: Optional context (e.g., conversation history, file paths)
        
        Returns:
            Routing decision as dictionary
        """
        if self.model is None:
            self.load_orchestrator_model()
        
        # Construct prompt
        prompt = f"""{self.system_prompt}

User Query: {user_query}

Routing Decision (JSON):"""
        
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=64,  # Reduced from 512 - routing decisions are small JSON objects
                    temperature=0.3,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract JSON from response
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = response[json_start:json_end]
                routing_decision = json.loads(json_str)
                
                logger.info(f"Routing decision: {routing_decision.get('intent', 'unknown')}")
                return routing_decision
            else:
                logger.warning("Could not extract JSON from response")
                return self._fallback_routing(user_query)
        
        except Exception as e:
            logger.error(f"Error during routing: {e}")
            return self._fallback_routing(user_query)
    
    def _fallback_routing(self, user_query: str) -> Dict:
        """Fallback routing based on simple keyword matching."""
        query_lower = user_query.lower()
        
        if any(word in query_lower for word in ['summarize', 'summary', 'tldr']):
            return {'intent': 'summarize', 'routing_decision': {'model': 'summarizer', 'action': 'summarize'}}
        elif any(word in query_lower for word in ['code', 'function', 'program', 'script']):
            return {'intent': 'code', 'routing_decision': {'model': 'coder', 'action': 'generate'}}
        elif any(word in query_lower for word in ['solve', 'calculate', 'math', 'equation']):
            return {'intent': 'math', 'routing_decision': {'model': 'math', 'action': 'solve'}}
        elif any(word in query_lower for word in ['ocr', 'extract text', 'read image']):
            return {'intent': 'ocr', 'routing_decision': {'model': 'ocr', 'action': 'extract_text'}}
        elif any(word in query_lower for word in ['classify image', 'what is in', 'identify']):
            return {'intent': 'vision', 'routing_decision': {'model': 'vision', 'action': 'classify'}}
        elif any(word in query_lower for word in ['hi', 'hello', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening', 'how are you', 'who are you', 'what is your name', 'tell me a joke']):
            return {'intent': 'greeting', 'routing_decision': {'model': 'orchestrator', 'action': 'chat'}}
        elif len(query_lower.split()) < 10 and any(word in query_lower for word in ['what', 'who', 'how', 'why']) and '?' in query_lower:
             # Heuristic: Short questions starting with wh- words are often conversation if not specific
             return {'intent': 'conversation', 'routing_decision': {'model': 'orchestrator', 'action': 'chat'}}
        
        # File operations fallback
        elif 'list files' in query_lower or 'list directory' in query_lower or 'ls ' in query_lower:
            path = self._extract_path(user_query)
            return {
                'intent': 'tool_use', 
                'routing_decision': {
                    'model': 'file_tools', 
                    'action': 'list_directory',
                    'parameters': {'path': path or '.'}
                }
            }
        elif 'read file' in query_lower or 'cat ' in query_lower or 'show content' in query_lower:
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
        elif 'search in' in query_lower or 'find in' in query_lower or 'open the files' in query_lower or 'check the files' in query_lower:
            # "Search for X in Y" or "Open files and find X"
            path = self._extract_path(user_query)
            
            # If no path in query, try to find from context
            if not path and hasattr(self, 'last_active_path'):
                 path = self.last_active_path
            
            # If still no path, check history in context if available
            # Note: context is passed to route_request but not directly to _fallback_routing in current signature
            # We need to update the signature or rely on instance state
            
            content_search = None
            if 'find' in query_lower:
                parts = user_query.split('find')
                if len(parts) > 1:
                    content_search = parts[1].strip().split(' in ')[0].strip()
            elif 'fail' in query_lower:
                content_search = 'fail'
            
            return {
                'intent': 'tool_use',
                'routing_decision': {
                    'model': 'file_tools',
                    'action': 'search_files',
                    'parameters': {
                        'directory': path or '.', 
                        'pattern': '*',
                        'content_search': content_search
                    }
                }
            }
                
        else:
            return {'intent': 'answer_question', 'routing_decision': {'model': 'extractor', 'action': 'answer'}}

    def _extract_path(self, text: str) -> Optional[str]:
        """Extract file path from text."""
        import re
        # Try to find quoted path first
        quoted = re.search(r'"([^"]+)"', text)
        if quoted:
            return quoted.group(1)
        
        quoted_single = re.search(r"'([^']+)'", text)
        if quoted_single:
            return quoted_single.group(1)
            
        # Try to find path at the end of string
        # Look for common path indicators like /, \, C:, .
        words = text.split()
        for word in reversed(words):
            if '/' in word or '\\' in word or ':' in word or '.' in word:
                return word.strip('",\'')
        
        return None

    def route_request(self, user_query: str, context: Optional[Dict] = None) -> Dict:
        """
        Route a user request to the appropriate model/tool.
        
        Args:
            user_query: User's query
            context: Optional context (e.g., conversation history, file paths)
        
        Returns:
            Routing decision as dictionary
        """
        # Extract path from query and save as last active path
        path = self._extract_path(user_query)
        if path:
            self.last_active_path = path
            
        # Try to recover path from history if not in query
        if not path and context and 'history' in context:
            # Look backwards in history for a path
            for item in reversed(context['history']):
                hist_query = item.get('query', '')
                hist_path = self._extract_path(hist_query)
                if hist_path:
                    self.last_active_path = hist_path
                    break
        
        if self.model is None:
            self.load_orchestrator_model()
        
        # Construct prompt
        prompt = f"""{self.system_prompt}

User Query: {user_query}

Routing Decision (JSON):"""
        
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=64,  # Reduced from 512 - routing decisions are small JSON objects
                    temperature=0.3,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract JSON from response
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = response[json_start:json_end]
                routing_decision = json.loads(json_str)
                
                logger.info(f"Routing decision: {routing_decision.get('intent', 'unknown')}")
                return routing_decision
            else:
                logger.warning("Could not extract JSON from response")
                return self._fallback_routing(user_query)
        
        except Exception as e:
            logger.error(f"Error during routing: {e}")
            return self._fallback_routing(user_query)
    
    def _fallback_routing(self, user_query: str) -> Dict:
        """Fallback routing based on simple keyword matching."""
        query_lower = user_query.lower()
        
        if any(word in query_lower for word in ['summarize', 'summary', 'tldr']):
            return {'intent': 'summarize', 'routing_decision': {'model': 'summarizer', 'action': 'summarize'}}
        elif any(word in query_lower for word in ['code', 'function', 'program', 'script']):
            return {'intent': 'code', 'routing_decision': {'model': 'coder', 'action': 'generate'}}
        elif any(word in query_lower for word in ['solve', 'calculate', 'math', 'equation']):
            return {'intent': 'math', 'routing_decision': {'model': 'math', 'action': 'solve'}}
        elif any(word in query_lower for word in ['ocr', 'extract text', 'read image']):
            return {'intent': 'ocr', 'routing_decision': {'model': 'ocr', 'action': 'extract_text'}}
        elif any(word in query_lower for word in ['classify image', 'what is in', 'identify']):
            return {'intent': 'vision', 'routing_decision': {'model': 'vision', 'action': 'classify'}}
        elif any(word in query_lower for word in ['hi', 'hello', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening', 'how are you', 'who are you', 'what is your name', 'tell me a joke']):
            return {'intent': 'greeting', 'routing_decision': {'model': 'orchestrator', 'action': 'chat'}}
        elif len(query_lower.split()) < 10 and any(word in query_lower for word in ['what', 'who', 'how', 'why']) and '?' in query_lower:
             # Heuristic: Short questions starting with wh- words are often conversation if not specific
             return {'intent': 'conversation', 'routing_decision': {'model': 'orchestrator', 'action': 'chat'}}
        
        # File operations fallback
        elif 'list files' in query_lower or 'list directory' in query_lower or 'ls ' in query_lower:
            path = self._extract_path(user_query)
            return {
                'intent': 'tool_use', 
                'routing_decision': {
                    'model': 'file_tools', 
                    'action': 'list_directory',
                    'parameters': {'path': path or '.'}
                }
            }
        elif 'read file' in query_lower or 'cat ' in query_lower or 'show content' in query_lower:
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
        elif 'search in' in query_lower or 'find in' in query_lower or 'open the files' in query_lower or 'check the files' in query_lower:
            # "Search for X in Y" or "Open files and find X"
            path = self._extract_path(user_query)
            
            # If no path in query, try to find from context
            if not path and hasattr(self, 'last_active_path'):
                 path = self.last_active_path
            
            content_search = None
            if 'find' in query_lower:
                parts = user_query.split('find')
                if len(parts) > 1:
                    content_search = parts[1].strip().split(' in ')[0].strip()
            elif 'fail' in query_lower:
                content_search = 'fail'
            
            return {
                'intent': 'tool_use',
                'routing_decision': {
                    'model': 'file_tools',
                    'action': 'search_files',
                    'parameters': {
                        'directory': path or '.', 
                        'pattern': '*',
                        'content_search': content_search
                    }
                }
            }
                
        else:
            return {'intent': 'answer_question', 'routing_decision': {'model': 'extractor', 'action': 'answer'}}

    def execute(self, user_query: str, context: Optional[Dict] = None) -> Dict:
        """
        Execute a user request end-to-end.
        
        Args:
            user_query: User's query
            context: Optional context
        
        Returns:
            Execution result
        """
        # Route the request
        # Route the request
        routing = self.route_request(user_query, context)
        
        # Execute based on routing decision
        if routing.get('multi_step', False):
            return self._execute_multi_step(routing, user_query, context)
        else:
            return self._execute_single_step(routing, user_query, context)
    
    def _execute_single_step(self, routing: Dict, user_query: str, context: Optional[Dict]) -> Dict:
        """Execute a single-step request."""
        decision = routing.get('routing_decision', {})
        model_name = decision.get('model')
        action = decision.get('action')
        parameters = decision.get('parameters', {})
        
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
            
            # Handle specialist models
            service = self._get_service(model_name)
            
            if service is None:
                # Handle orchestrator self-execution
                if model_name == 'orchestrator':
                    return self._execute_orchestrator_action(action, user_query, parameters)
                    
                return {
                    'success': False,
                    'error': f'Unknown model: {model_name}'
                }
            
            # Execute action based on model type
            result = self._call_service_action(service, action, user_query, parameters, context)
            
            return {
                'success': True,
                'intent': routing.get('intent'),
                'model': model_name,
                'action': action,
                'result': result
            }
        
        except Exception as e:
            logger.error(f"Error executing request: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _execute_multi_step(self, routing: Dict, user_query: str, context: Optional[Dict]) -> Dict:
        """Execute a multi-step request."""
        steps = routing.get('steps', [])
        results = []
        
        for step in steps:
            model_name = step.get('model')
            action = step.get('action')
            parameters = step.get('parameters', {})
            
            try:
                service = self._get_service(model_name)
                result = self._call_service_action(service, action, user_query, parameters, context)
                results.append({
                    'step': step.get('step'),
                    'model': model_name,
                    'result': result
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
    
    def _call_service_action(self, service: Any, action: str, query: str, parameters: Dict, context: Optional[Dict]) -> Any:
        """Call a specific action on a service."""
        # Map actions to service methods
        if action == 'summarize':
            return service.summarize(query, **parameters)
        elif action == 'generate':
            return service.generate_code(query, **parameters)
        elif action == 'solve':
            return service.solve_problem(query, **parameters)
        elif action == 'extract_text':
            image_path = context.get('image_path') if context else None
            return service.extract_text(image_path, **parameters)
        elif action == 'classify':
            image_path = context.get('image_path') if context else None
            return service.classify(image_path, **parameters)
        elif action == 'answer':
            context_text = context.get('context', '') if context else ''
            return service.answer_question(query, context_text, **parameters)
        elif service == 'file_tools_wrapper':
            return self._execute_file_tool(action, parameters)
        else:
            raise ValueError(f"Unknown action: {action}")

    def _execute_file_tool(self, action: str, parameters: Dict) -> Any:
        """Execute a file tool action via MCP Server."""
        try:
            # Map action to tool name if necessary, or use action directly
            # The routing rules usually map action to the tool function name
            return self.mcp_server.call_tool(action, **parameters)
        except Exception as e:
            logger.error(f"Error executing file tool {action}: {e}")
            return f"Error: {str(e)}"

    def _execute_orchestrator_action(self, action: str, query: str, parameters: Dict) -> Dict:
        """Execute an action using the orchestrator model itself."""
        if action == 'chat':
            response = self._generate_chat_response(query, parameters)
            return {
                'success': True,
                'intent': 'greeting' if 'greeting' in str(parameters) else 'conversation',
                'model': 'orchestrator',
                'action': 'chat',
                'result': response
            }
        else:
            return {'success': False, 'error': f"Unknown orchestrator action: {action}"}

    def _generate_chat_response(self, query: str, parameters: Dict) -> str:
        """Generate a conversational response using the orchestrator model."""
        if self.model is None:
            self.load_orchestrator_model()
            
        # Simple chat prompt
        system_prompt = "You are a helpful, friendly AI assistant. Respond to the user's message concisely and politely."
        
        # Format prompt for TinyLlama/Chat models
        # <|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>
        prompt = f"<|system|>\n{system_prompt}</s>\n<|user|>\n{query}</s>\n<|assistant|>"
        
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=96,  # Reduced from 128 for faster chat responses
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode with special tokens to split correctly
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
            if "<|assistant|>" in full_response:
                response = full_response.split("<|assistant|>")[-1]
                response = response.replace("</s>", "").strip()
            else:
                # Fallback if special tokens are stripped or missing
                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                # Try to remove system/user prompt if present in decoded text (unlikely with skip_special_tokens=True but possible)
                if system_prompt in response:
                    response = response.replace(system_prompt, "")
                if query in response:
                    response = response.replace(query, "")
                response = response.strip()
                
            return response
            
        except Exception as e:
            logger.error(f"Error generating chat response: {e}")
            return "I'm sorry, I couldn't generate a response at the moment."
