"""
Unified inference API abstracting all runtime implementations.

Provides a single interface for:
- Base model loading/unloading
- Adapter loading/unloading
- Text inference
- Vision inference
- Tool-calling inference
- OCR inference

Automatically selects and manages the appropriate runtime.
"""

import logging
from typing import Optional, Dict, Any, List, Union
from pathlib import Path
import time

from .runtime_auto import get_runtime, detect_hardware

logger = logging.getLogger(__name__)


class UnifiedInference:
    """
    Unified inference API for all runtimes.
    
    Abstracts llama.cpp, vLLM, and other runtimes behind a single interface.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize unified inference API.
        
        Args:
            config: Optional runtime configuration
        """
        self.config = config or {}
        self.runtime = None
        self.hw_info = detect_hardware()
        
        logger.info(f"Initializing unified inference API")
        logger.info(f"Hardware: {self.hw_info}")
    
    def initialize(self) -> bool:
        """
        Initialize the runtime.
        
        Returns:
            True if successful
        """
        try:
            self.runtime = get_runtime(self.config)
            logger.info(f"Runtime initialized: {self.runtime.get_info()['runtime']}")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize runtime: {e}")
            return False
    
    def load_base_model(
        self,
        model_path: str,
        context_length: int = 2048,
        **kwargs
    ) -> bool:
        """
        Load base model into memory.
        
        Args:
            model_path: Path to model file (GGUF for llama.cpp, HF for vLLM)
            context_length: Context window size
            **kwargs: Additional runtime-specific parameters
            
        Returns:
            True if successful
        """
        if self.runtime is None:
            if not self.initialize():
                return False
        
        logger.info(f"Loading base model: {model_path}")
        return self.runtime.load_base_model(model_path, context_length, **kwargs)
    
    def load_adapter(
        self,
        adapter_name: str,
        adapter_path: Optional[str] = None
    ) -> bool:
        """
        Load LoRA adapter.
        
        Args:
            adapter_name: Adapter name (ocr, vision, code, math, knowledge, summary)
            adapter_path: Optional path to adapter (auto-detected if not provided)
            
        Returns:
            True if successful (load time should be <50ms)
        """
        if self.runtime is None:
            return False
            
        return self.runtime.load_adapter(adapter_name, adapter_path)
    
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
            messages: List of message dicts [{'role': 'user', 'content': '...'}]
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with 'text' and metadata
        """
        if self.runtime is None:
            return {'text': '', 'error': 'Runtime not initialized'}
            
        return self.runtime.chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            **kwargs
        )
    
    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs
    ):
        """
        Stream chat completion tokens.
        
        Yields:
            Dictionary chunks with 'token' key
        """
        if self.runtime is None:
            yield {'error': 'Runtime not initialized'}
            return
        
        # Check if runtime supports streaming
        if hasattr(self.runtime, 'chat_stream'):
            yield from self.runtime.chat_stream(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                **kwargs
            )
        else:
            # Fallback to non-streaming
            result = self.runtime.chat(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                **kwargs
            )
            if result.get('text'):
                yield {'token': result['text']}
            if result.get('error'):
                yield {'error': result['error']}
    
    def unload_adapter(self) -> bool:
        """
        Unload current adapter.
        
        Returns:
            True if successful
        """
        if self.runtime is None:
            return True
        
        return self.runtime.unload_adapter()
    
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
            Dictionary with 'text', 'inference_time', 'tokens', etc.
        """
        if self.runtime is None:
            return {'text': '', 'error': 'Runtime not initialized'}
        
        return self.runtime.infer(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            **kwargs
        )
    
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
        if self.runtime is None:
            return {'text': '', 'error': 'Runtime not initialized'}
        
        return self.runtime.infer_vision(
            image_path=image_path,
            prompt=prompt,
            max_tokens=max_tokens,
            **kwargs
        )
    
    def infer_toolcall(
        self,
        prompt: str,
        tools: List[Dict[str, Any]],
        max_tokens: int = 512,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run inference with tool-calling support.
        
        Args:
            prompt: Input prompt
            tools: List of available tools
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with tool call information
        """
        # Format prompt with tool information
        tool_prompt = self._format_tool_prompt(prompt, tools)
        
        # Run inference
        result = self.infer(
            prompt=tool_prompt,
            max_tokens=max_tokens,
            **kwargs
        )
        
        # Parse tool calls from response
        if result.get('text'):
            result['tool_calls'] = self._parse_tool_calls(result['text'])
        
        return result
    
    def infer_ocr(
        self,
        image_path: str,
        language: str = 'en',
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run OCR inference.
        
        Args:
            image_path: Path to image file
            language: OCR language
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with extracted text and metadata
        """
        # Load OCR adapter if not already loaded
        current_adapter = self.get_loaded_adapter()
        if current_adapter != 'ocr':
            self.load_adapter('ocr')
        
        # Run vision inference with OCR prompt
        prompt = f"Extract all text from this image. Language: {language}"
        result = self.infer_vision(image_path, prompt, **kwargs)
        
        return result
    
    def get_embeddings(self, text: str) -> Optional[List[float]]:
        """
        Get text embeddings.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector or None
        """
        if self.runtime is None:
            return None
        
        if hasattr(self.runtime, 'get_embeddings'):
            return self.runtime.get_embeddings(text)
        
        logger.warning("Embeddings not supported by current runtime")
        return None
    
    def unload_model(self) -> bool:
        """
        Unload base model from memory.
        
        Returns:
            True if successful
        """
        if self.runtime is None:
            return True
        
        return self.runtime.unload_model()
    
    def get_loaded_adapter(self) -> Optional[str]:
        """
        Get name of currently loaded adapter.
        
        Returns:
            Adapter name or None
        """
        if self.runtime is None:
            return None
        
        info = self.runtime.get_info()
        return info.get('loaded_adapter')
    
    def get_runtime_info(self) -> Dict[str, Any]:
        """
        Get runtime and hardware information.
        
        Returns:
            Dictionary with runtime info
        """
        if self.runtime is None:
            return {
                'runtime': 'Not initialized',
                'hardware': str(self.hw_info)
            }
        
        return self.runtime.get_info()
    
    def _get_adapter_path(self, adapter_name: str) -> Optional[str]:
        """
        Get path to adapter by name.
        
        Args:
            adapter_name: Adapter name
            
        Returns:
            Path to adapter or None
        """
        # Look in standard adapter directory
        base_dir = Path(__file__).parent.parent / 'models' / 'adapters'
        adapter_dir = base_dir / adapter_name
        
        if adapter_dir.exists():
            # Look for adapter file
            for ext in ['.gguf', '.bin', '.safetensors']:
                adapter_file = adapter_dir / f'adapter{ext}'
                if adapter_file.exists():
                    return str(adapter_file)
        
        logger.warning(f"Adapter '{adapter_name}' not found in {base_dir}")
        return None
    
    def _format_tool_prompt(
        self,
        prompt: str,
        tools: List[Dict[str, Any]]
    ) -> str:
        """
        Format prompt with tool information.
        
        Args:
            prompt: Original prompt
            tools: List of tools
            
        Returns:
            Formatted prompt
        """
        tool_descriptions = []
        for tool in tools:
            desc = f"- {tool['name']}: {tool.get('description', '')}"
            tool_descriptions.append(desc)
        
        tools_text = "\n".join(tool_descriptions)
        
        formatted = f"""You have access to the following tools:
{tools_text}

User request: {prompt}

If you need to use a tool, respond with:
TOOL_CALL: tool_name(arg1="value1", arg2="value2")

Otherwise, respond normally.
"""
        return formatted
    
    def _parse_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """
        Parse tool calls from response text.
        
        Args:
            text: Response text
            
        Returns:
            List of tool calls
        """
        tool_calls = []
        
        # Simple parsing - look for TOOL_CALL: pattern
        import re
        pattern = r'TOOL_CALL:\s*(\w+)\((.*?)\)'
        matches = re.findall(pattern, text)
        
        for tool_name, args_str in matches:
            # Parse arguments (simplified)
            tool_calls.append({
                'tool': tool_name,
                'arguments': args_str
            })
        
        return tool_calls
    
    def __del__(self):
        """Cleanup on deletion."""
        if self.runtime is not None:
            try:
                self.unload_model()
            except Exception:
                pass
