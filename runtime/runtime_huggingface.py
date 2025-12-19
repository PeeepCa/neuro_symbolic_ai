"""
HuggingFace Transformers runtime for NVIDIA CUDA on Windows.

This is an alternative to vLLM for Windows systems where vLLM
doesn't compile properly. Uses HuggingFace Transformers with
CUDA acceleration.

Supports:
- NVIDIA CUDA GPUs on Windows
- HuggingFace models
- LoRA adapters via PEFT
- 4-bit and 8-bit quantization via bitsandbytes
"""

import logging
from typing import Optional, Dict, Any, List
from pathlib import Path
import time

logger = logging.getLogger(__name__)


class HuggingFaceRuntime:
    """
    Runtime wrapper for HuggingFace Transformers with CUDA.
    
    Works on Windows and Linux with NVIDIA GPUs.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize HuggingFace runtime.
        
        Args:
            config: Runtime configuration
                - quantization: Quantization format (4bit, 8bit, none)
                - gpu_memory_utilization: GPU memory usage (0.0-1.0)
                - device: Device to use ('cuda', 'cpu')
                - multi_model: Multi-model configuration (optional)
        """
        self.config = config
        self.quantization = config.get('quantization', '4bit')
        self.gpu_memory_util = config.get('gpu_memory_utilization', 0.9)
        self.device = config.get('device', 'cuda')
        
        # Multi-model support
        self.multi_model_config = config.get('multi_model', {})
        self.multi_model_enabled = self.multi_model_config.get('enabled', False)
        
        # Model storage
        self.router_model = None
        self.router_tokenizer = None
        self.specialist_models = {}  # {model_type: (model, tokenizer)}
        self.current_specialist = None
        self.model_metadata = {}  # Track loaded models
        
        # Legacy single-model support
        self.model = None
        self.tokenizer = None
        self.base_model_path = None
        self.loaded_adapter = None
        
        # Check for required imports
        self._transformers = None
        self._torch = None
        self._peft = None
        
        try:
            import torch
            self._torch = torch
            
            if torch.cuda.is_available():
                logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
                self.device = 'cuda'
            else:
                logger.warning("CUDA not available, falling back to CPU")
                self.device = 'cpu'
                
        except ImportError:
            logger.error("PyTorch not installed")
            
        try:
            import transformers
            self._transformers = transformers
            logger.info("HuggingFace Transformers imported successfully")
        except ImportError:
            logger.warning("transformers not installed. Install with: pip install transformers")
            
        try:
            from peft import PeftModel
            self._peft = PeftModel
            logger.info("PEFT imported successfully")
        except ImportError:
            logger.info("PEFT not installed (optional for LoRA adapters)")
        
        # Initialize multi-model system if enabled
        if self.multi_model_enabled:
            logger.info("Multi-model mode enabled")
            self._initialize_multi_model()

    
    def load_base_model(
        self,
        model_path: str,
        context_length: int = 2048,
        **kwargs
    ) -> bool:
        """
        Load base model into memory.
        
        Args:
            model_path: Path to model (HuggingFace format or local)
            context_length: Context window size
            **kwargs: Additional parameters
            
        Returns:
            True if successful
        """
        if self._transformers is None:
            logger.error("Transformers not available")
            return False
        
        try:
            logger.info(f"Loading base model from {model_path}")
            logger.info(f"Config: device={self.device}, quantization={self.quantization}")
            
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True
            )
            
            # Set up quantization config
            model_kwargs = {
                'trust_remote_code': True,
                'device_map': 'auto' if self.device == 'cuda' else None,
            }
            
            if self.quantization == '4bit' and self.device == 'cuda':
                try:
                    from transformers import BitsAndBytesConfig
                    model_kwargs['quantization_config'] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=self._torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4"
                    )
                    logger.info("Using 4-bit quantization")
                except ImportError:
                    logger.warning("bitsandbytes not available, loading without quantization")
                    
            elif self.quantization == '8bit' and self.device == 'cuda':
                try:
                    from transformers import BitsAndBytesConfig
                    model_kwargs['quantization_config'] = BitsAndBytesConfig(
                        load_in_8bit=True
                    )
                    logger.info("Using 8-bit quantization")
                except ImportError:
                    logger.warning("bitsandbytes not available, loading without quantization")
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                **model_kwargs
            )
            
            self.base_model_path = model_path
            logger.info("Base model loaded successfully with HuggingFace")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load base model: {e}")
            return False
    
    def load_adapter(
        self,
        adapter_path: str,
        adapter_name: Optional[str] = None
    ) -> bool:
        """
        Load LoRA adapter.
        
        Args:
            adapter_path: Path to LoRA adapter
            adapter_name: Optional adapter name for tracking
            
        Returns:
            True if successful
        """
        if self.model is None:
            logger.error("Base model not loaded")
            return False
        
        if self._peft is None:
            logger.error("PEFT not installed, cannot load adapters")
            return False
        
        try:
            start_time = time.time()
            adapter_path = Path(adapter_path)
            
            if not adapter_path.exists():
                logger.error(f"Adapter not found: {adapter_path}")
                return False
            
            logger.info(f"Loading adapter from {adapter_path}")
            
            # Unload previous adapter if exists
            if self.loaded_adapter is not None:
                self.unload_adapter()
            
            # Load adapter using PEFT
            self.model = self._peft.from_pretrained(
                self.model,
                str(adapter_path)
            )
            
            self.loaded_adapter = {
                'path': str(adapter_path),
                'name': adapter_name or adapter_path.stem,
            }
            
            load_time = (time.time() - start_time) * 1000
            logger.info(f"Adapter '{adapter_name}' loaded in {load_time:.1f}ms")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load adapter: {e}")
            return False
    
    def unload_adapter(self) -> bool:
        """
        Unload current LoRA adapter.
        
        Returns:
            True if successful
        """
        if self.loaded_adapter is None:
            return True
        
        try:
            logger.info(f"Unloading adapter '{self.loaded_adapter['name']}'")
            # PEFT models can be merged or unloaded
            if hasattr(self.model, 'unload'):
                self.model.unload()
            self.loaded_adapter = None
            logger.info("Adapter unloaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to unload adapter: {e}")
            return False
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run chat completion.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with 'text' and metadata
        """
        # Use multi-model system if enabled
        if self.multi_model_enabled:
            # Extract last user message for routing
            user_msg = next((m['content'] for m in reversed(messages) if m.get('role') == 'user'), '')
            return self.infer_multi_model(
                prompt=user_msg,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
        
        # Legacy single-model mode
        if self.model is None or self.tokenizer is None:
            return {
                'text': '',
                'error': 'Model not loaded'
            }
        
        try:
            start_time = time.time()
            
            # Format messages using tokenizer's chat template if available
            if hasattr(self.tokenizer, 'apply_chat_template'):
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            else:
                # Fallback to simple formatting
                prompt = self._format_chat_messages(messages)
            
            # Tokenize
            inputs = self.tokenizer(prompt, return_tensors="pt")
            if self.device == 'cuda':
                inputs = inputs.to('cuda')
            
            # Generate
            with self._torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id,
                    **kwargs
                )
            
            # Decode
            generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            inference_time = time.time() - start_time
            
            return {
                'text': text,
                'inference_time': inference_time,
                'tokens': len(generated_ids),
                'adapter': self.loaded_adapter['name'] if self.loaded_adapter else None,
            }
            
        except Exception as e:
            logger.error(f"Chat completion failed: {e}")
            return {
                'text': '',
                'error': str(e)
            }
    
    def _format_chat_messages(self, messages: List[Dict[str, str]]) -> str:
        """
        Format chat messages into a prompt string.
        
        Args:
            messages: List of message dicts
            
        Returns:
            Formatted prompt string
        """
        prompt_parts = []
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            if role == 'system':
                prompt_parts.append(f"System: {content}")
            elif role == 'user':
                prompt_parts.append(f"User: {content}")
            elif role == 'assistant':
                prompt_parts.append(f"Assistant: {content}")
        
        prompt_parts.append("Assistant:")
        return "\n".join(prompt_parts)
    
    def infer(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run text inference.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            stop: Stop sequences
            **kwargs: Additional generation parameters
            
        Returns:
            Dictionary with 'text' and metadata
        """
        # Use multi-model system if enabled
        if self.multi_model_enabled:
            result = self.infer_multi_model(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
            # Apply stop sequences
            if stop and 'text' in result:
                for stop_seq in stop:
                    if stop_seq in result['text']:
                        result['text'] = result['text'][:result['text'].index(stop_seq)]
            return result
        
        # Legacy single-model mode
        if self.model is None or self.tokenizer is None:
            return {
                'text': '',
                'error': 'Model not loaded'
            }
        
        try:
            start_time = time.time()
            
            # Tokenize
            inputs = self.tokenizer(prompt, return_tensors="pt")
            if self.device == 'cuda':
                inputs = inputs.to('cuda')
            
            # Generate
            with self._torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id,
                    **kwargs
                )
            
            # Decode
            generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            # Apply stop sequences
            if stop:
                for stop_seq in stop:
                    if stop_seq in text:
                        text = text[:text.index(stop_seq)]
            
            inference_time = time.time() - start_time
            
            return {
                'text': text,
                'inference_time': inference_time,
                'tokens': len(generated_ids),
                'adapter': self.loaded_adapter['name'] if self.loaded_adapter else None,
            }
            
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            return {
                'text': '',
                'error': str(e)
            }
    
    def infer_vision(
        self,
        image_path: str,
        prompt: str,
        max_tokens: int = 512,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run vision inference.
        
        Args:
            image_path: Path to image file
            prompt: Text prompt
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with 'text' and metadata
        """
        logger.warning("Vision inference requires a multimodal model setup")
        return {
            'text': '',
            'error': 'Vision inference not yet implemented'
        }
    
    def unload_model(self) -> bool:
        """
        Unload base model from memory.
        
        Returns:
            True if successful
        """
        try:
            if self.loaded_adapter is not None:
                self.unload_adapter()
            
            if self.model is not None:
                logger.info("Unloading base model")
                del self.model
                self.model = None
                self.tokenizer = None
                self.base_model_path = None
                
                # Force GPU memory cleanup
                if self._torch and self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to unload model: {e}")
            return False
    
    # ===== Multi-Model Support Methods =====
    
    def _initialize_multi_model(self) -> None:
        """Initialize multi-model system from adapters.yaml."""
        try:
            # Load adapters config from file reference
            import yaml
            adapters_config_path = self.multi_model_config.get('adapters_config', 'configs/adapters.yaml')
            adapters_config = {}
            
            try:
                with open(adapters_config_path, 'r') as f:
                    adapters_config = yaml.safe_load(f) or {}
                logger.info(f"Loaded adapters config from {adapters_config_path}")
            except Exception as e:
                logger.warning(f"Could not load adapters config: {e}")
            
            # Store adapters for later use
            self.adapters_config = adapters_config.get('adapters', {})
            
            if self.multi_model_config.get('keep_router_loaded', True):
                router_config = self.adapters_config.get('router', {})
                if router_config:
                    logger.info("Loading persistent router model...")
                    self.load_router_model()
                else:
                    logger.warning("Router config not found in adapters.yaml, multi-model disabled")
                    self.multi_model_enabled = False
                    
            # Register all adapters as available specialists
            for name, spec in self.adapters_config.items():
                if name != 'router':
                    self.model_metadata[name] = spec
                    
            specialist_names = [k for k in self.adapters_config.keys() if k != 'router']
            logger.info(f"Multi-model initialized. Available specialists: {specialist_names}")
            
        except Exception as e:
            logger.error(f"Failed to initialize multi-model system: {e}")
            self.multi_model_enabled = False
    
    def load_router_model(self) -> bool:
        """
        Load the router model (kept in memory for fast routing).
        
        Returns:
            True if successful
        """
        if self._transformers is None:
            logger.error("Transformers not available")
            return False
        
        try:
            # Get router config from adapters config (loaded from adapters.yaml)
            router_config = getattr(self, 'adapters_config', {}).get('router', {})
            model_id = router_config.get('model_id')
            
            if not model_id:
                logger.error("Router model_id not configured in adapters.yaml")
                return False
            
            logger.info(f"Loading router model: {model_id}")
            
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            # Load tokenizer
            self.router_tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True
            )
            
            # Load model with quantization
            model_kwargs = {
                'trust_remote_code': True,
                'device_map': 'auto' if self.device == 'cuda' else None,
            }
            
            quantization = router_config.get('quantization', '4bit')
            if quantization == '4bit' and self.device == 'cuda':
                model_kwargs['quantization_config'] = self._get_4bit_config()
            
            self.router_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                **model_kwargs
            )
            
            self.model_metadata['router'] = {
                'model_id': model_id,
                'quantization': quantization,
                'loaded_at': time.time()
            }
            
            logger.info(f"Router model loaded successfully: {model_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load router model: {e}")
            return False
    
    def load_specialist_model(self, model_type: str) -> bool:
        """
        Load a specialist model on-demand.
        
        Args:
            model_type: Type of specialist ('main', 'fallback', 'code')
            
        Returns:
            True if successful
        """
        if self._transformers is None:
            logger.error("Transformers not available")
            return False
        
        try:
            # Get specialist config from adapters config (loaded from adapters.yaml)
            specialist_config = getattr(self, 'adapters_config', {}).get(model_type)
            
            if not specialist_config:
                logger.error(f"Specialist '{model_type}' not configured in adapters.yaml")
                return False
            
            model_id = specialist_config.get('model_id')
            logger.info(f"Loading specialist model '{model_type}': {model_id}")
            
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            # Check if we need to unload previous specialist
            if self.current_specialist and self.current_specialist != model_type:
                self.unload_specialist_model(self.current_specialist)
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True
            )
            
            # Load model with quantization
            model_kwargs = {
                'trust_remote_code': True,
                'device_map': 'auto' if self.device == 'cuda' else None,
            }
            
            quantization = specialist_config.get('quantization', '4bit')
            if quantization == '4bit' and self.device == 'cuda':
                model_kwargs['quantization_config'] = self._get_4bit_config()
            
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                **model_kwargs
            )
            
            # Store specialist
            self.specialist_models[model_type] = (model, tokenizer)
            self.current_specialist = model_type
            
            self.model_metadata[model_type] = {
                'model_id': model_id,
                'quantization': quantization,
                'loaded_at': time.time()
            }
            
            logger.info(f"Specialist '{model_type}' loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load specialist '{model_type}': {e}")
            return False
    
    def unload_specialist_model(self, model_type: str) -> bool:
        """
        Unload a specialist model to free memory.
        
        Args:
            model_type: Type of specialist to unload
            
        Returns:
            True if successful
        """
        try:
            if model_type in self.specialist_models:
                logger.info(f"Unloading specialist '{model_type}'")
                model, tokenizer = self.specialist_models[model_type]
                
                del model
                del tokenizer
                del self.specialist_models[model_type]
                
                if model_type in self.model_metadata:
                    del self.model_metadata[model_type]
                
                if self.current_specialist == model_type:
                    self.current_specialist = None
                
                # Force GPU cleanup
                if self._torch and self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
                
                logger.info(f"Specialist '{model_type}' unloaded")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to unload specialist '{model_type}': {e}")
            return False
    
    def route_query(self, query: str) -> str:
        """
        Use router model to classify query and determine specialist.
        
        Args:
            query: User query
            
        Returns:
            Specialist type ('main', 'fallback', 'code')
        """
        if not self.router_model or not self.router_tokenizer:
            logger.warning("Router not loaded, defaulting to 'main'")
            return 'main'
        
        try:
            # Simple routing logic based on keywords
            routing_config = self.multi_model_config.get('routing', {})
            
            query_lower = query.lower()
            query_words = query.split()
            
            # Check for simple tasks
            simple_keywords = routing_config.get('simple_task_keywords', [])
            if any(kw in query_lower for kw in simple_keywords):
                logger.debug("Routing to 'fallback' (simple task)")
                return 'fallback'
            
            # Check for short queries
            if routing_config.get('use_fallback_for_short_queries', True):
                threshold = routing_config.get('short_query_threshold', 10)
                if len(query_words) < threshold:
                    logger.debug("Routing to 'fallback' (short query)")
                    return 'fallback'
            
            # Check for code tasks
            code_keywords = routing_config.get('code_task_keywords', [])
            if any(kw in query_lower for kw in code_keywords):
                logger.debug("Routing to 'code'")
                return 'code'
            
            # Default to main model
            logger.debug("Routing to 'main'")
            return 'main'
            
        except Exception as e:
            logger.error(f"Routing failed: {e}, defaulting to 'main'")
            return 'main'
    
    def infer_multi_model(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run inference using multi-model system.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with 'text' and metadata
        """
        try:
            # Route to appropriate specialist
            specialist_type = self.route_query(prompt)
            
            # Load specialist if not loaded
            if specialist_type not in self.specialist_models:
                if not self.load_specialist_model(specialist_type):
                    logger.error(f"Failed to load specialist '{specialist_type}', falling back to main")
                    specialist_type = 'main'
                    if not self.load_specialist_model('main'):
                        return {'text': '', 'error': 'Failed to load any specialist model'}
            
            # Get specialist model and tokenizer
            model, tokenizer = self.specialist_models[specialist_type]
            
            # Run inference
            start_time = time.time()
            
            inputs = tokenizer(prompt, return_tensors="pt")
            if self.device == 'cuda':
                inputs = inputs.to('cuda')
            
            with self._torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=tokenizer.eos_token_id,
                    **kwargs
                )
            
            generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
            text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            inference_time = time.time() - start_time
            
            return {
                'text': text,
                'inference_time': inference_time,
                'tokens': len(generated_ids),
                'specialist': specialist_type,
                'model_id': self.model_metadata.get(specialist_type, {}).get('model_id')
            }
            
        except Exception as e:
            logger.error(f"Multi-model inference failed: {e}")
            return {
                'text': '',
                'error': str(e)
            }
    
    def _get_4bit_config(self):
        """Get 4-bit quantization configuration."""
        try:
            from transformers import BitsAndBytesConfig
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self._torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        except ImportError:
            logger.warning("bitsandbytes not available")
            return None
    
    def get_loaded_models(self) -> List[str]:
        """
        Get list of currently loaded models.
        
        Returns:
            List of loaded model names
        """
        loaded = []
        if self.router_model:
            loaded.append('router')
        loaded.extend(self.specialist_models.keys())
        return loaded
    
    # ===== End Multi-Model Support =====
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get runtime information.
        
        Returns:
            Dictionary with runtime info
        """
        info = {
            'runtime': 'HuggingFace',
            'quantization': self.quantization,
            'device': self.device,
            'gpu_memory_util': self.gpu_memory_util,
        }
        
        # Add multi-model info if enabled
        if self.multi_model_enabled:
            info['multi_model'] = True
            info['router_loaded'] = self.router_model is not None
            info['loaded_specialists'] = list(self.specialist_models.keys())
            info['current_specialist'] = self.current_specialist
            info['model_metadata'] = self.model_metadata
        else:
            info['model_loaded'] = self.model is not None
            info['base_model'] = self.base_model_path
            info['loaded_adapter'] = self.loaded_adapter['name'] if self.loaded_adapter else None
        
        return info
