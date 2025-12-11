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
        """
        self.config = config
        self.quantization = config.get('quantization', '4bit')
        self.gpu_memory_util = config.get('gpu_memory_utilization', 0.9)
        self.device = config.get('device', 'cuda')
        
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
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get runtime information.
        
        Returns:
            Dictionary with runtime info
        """
        return {
            'runtime': 'HuggingFace',
            'quantization': self.quantization,
            'device': self.device,
            'gpu_memory_util': self.gpu_memory_util,
            'model_loaded': self.model is not None,
            'base_model': self.base_model_path,
            'loaded_adapter': self.loaded_adapter['name'] if self.loaded_adapter else None,
        }
