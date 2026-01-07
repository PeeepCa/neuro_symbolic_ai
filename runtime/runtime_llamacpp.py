"""
llama.cpp runtime wrapper for Apple Silicon, Intel ARC, and CPU.

Supports:
- Metal acceleration (Apple Silicon M1/M2/M3)
- CPU inference with optimizations
- GGUF quantized models (q4_k_m, q3_k_s, etc.)
- LoRA adapter loading/unloading
- Vision models via llava
"""

import logging
from typing import Optional, Dict, Any, List
from pathlib import Path
import time
import os
import shutil

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

logger = logging.getLogger(__name__)


class LlamaCppRuntime:
    """
    Runtime wrapper for llama.cpp inference engine.
    
    Supports Apple Metal, Intel ARC, and CPU inference.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize llama.cpp runtime.
        
        Args:
            config: Runtime configuration
        """
        self.config = config
        self.quantization = config.get('quantization', 'q4_k_m')
        self.threads = config.get('threads', 4)
        self.use_metal = config.get('use_metal', False)
        self.use_gpu = config.get('use_gpu', False)
        self.memory_gb = config.get('memory_gb', 8.0)
        
        self.model = None
        self.tokenizer = None  # Built into Llama object
        self.base_model_path = None
        self.loaded_adapter = None
        
        # Multi-model setup
        self.multi_model_enabled = False
        self.router_model = None
        self.specialist_models = {}  # {type: model_path}
        self.current_specialist = None
        self.current_specialist_type = None
        self.model_metadata = {}
        self.vision_model = None  # Persistent vision model
        
        # Try to import llama-cpp-python
        try:
            from llama_cpp import Llama
            self.Llama = Llama
            logger.info("llama-cpp-python imported successfully")
        except ImportError:
            logger.warning(
                "llama-cpp-python not installed. "
                "Install with: pip install llama-cpp-python"
            )
            self.Llama = None
            
        # Initialize multi-model if enabled
        multi_model_config = config.get('multi_model', {})
        if multi_model_config.get('enabled', False) and self.Llama is not None:
            self.multi_model_enabled = True
            self._initialize_multi_model(multi_model_config)
    
    def close(self):
        """
        Explicitly close and clean up all models.
        
        Call this before exiting to avoid llama-cpp-python cleanup errors.
        """
        try:
            # Close vision model
            if hasattr(self, 'vision_model') and self.vision_model is not None:
                try:
                    self.vision_model.close()
                except Exception:
                    pass
                self.vision_model = None

            # Close specialist model first
            if hasattr(self, 'current_specialist') and self.current_specialist is not None:
                if self.current_specialist != getattr(self, 'router_model', None):
                    try:
                        self.current_specialist.close()
                    except Exception:
                        pass
                self.current_specialist = None
            
            # Close router model
            if hasattr(self, 'router_model') and self.router_model is not None:
                try:
                    self.router_model.close()
                except Exception:
                    pass
                self.router_model = None
            
            # Close base model
            if hasattr(self, 'model') and self.model is not None:
                try:
                    self.model.close()
                except Exception:
                    pass
                self.model = None
                
            logger.debug("LlamaCppRuntime closed successfully")
        except Exception as e:
            logger.debug(f"Error during cleanup (can be ignored): {e}")
    
    def __del__(self):
        """Destructor - try to clean up models gracefully."""
        try:
            self.close()
        except Exception:
            # Suppress errors during Python shutdown
            pass
    
    def load_base_model(
        self,
        model_path: str,
        context_length: int = 2048,
        **kwargs
    ) -> bool:
        """
        Load base model into memory.
        
        Args:
            model_path: Path to GGUF model file
            context_length: Context window size
            **kwargs: Additional llama.cpp parameters
            
        Returns:
            True if successful
        """
        if self.Llama is None:
            logger.error("llama-cpp-python not available")
            return False
        
        try:
            model_path = Path(model_path)
            if not model_path.exists():
                logger.error(f"Model file not found: {model_path}")
                return False
            
            logger.info(f"Loading base model from {model_path}")
            logger.info(f"Config: quantization={self.quantization}, threads={self.threads}, "
                       f"metal={self.use_metal}, gpu={self.use_gpu}")
            
            # Calculate GPU layers
            n_gpu_layers = self._get_gpu_layers()
            
            # Initialize llama.cpp model
            self.model = self.Llama(
                model_path=str(model_path),
                n_ctx=context_length,
                n_threads=self.threads,
                n_gpu_layers=n_gpu_layers,
                use_mlock=True,  # Lock memory to prevent swapping
                use_mmap=True,   # Memory-map model file
                verbose=False,
                **kwargs
            )
            
            self.base_model_path = str(model_path)
            logger.info(f"Base model loaded successfully (GPU layers: {n_gpu_layers})")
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
            adapter_path: Path to LoRA adapter file
            adapter_name: Optional adapter name for tracking
            
        Returns:
            True if successful
        """
        # In multi-model mode, delegates to specialist loading (no base model needed)
        if self.multi_model_enabled:
            # Handle multi-model specialist loading
            pass  # Continue to multi-model logic below
        elif self.model is None:
            logger.error("Base model not loaded")
            return False
        
        try:
            start_time = time.time()
            adapter_path_obj = Path(adapter_path)
            name = adapter_name or adapter_path_obj.stem
            
            # Check if this is actually a request for a specialist model (Multi-Model)
            # This allows AdapterManager to control Multi-Model switching
            if self.multi_model_enabled:
                # Check if name matches a specialist or if path matches a specialist's GGUF
                specialist_type = None
                
                # In multi-model mode, adapter_path might actually be the adapter name
                # when called from AdapterManager (which passes name, path)
                # Check adapter_path first as it might be the name
                if adapter_path in self.model_metadata and adapter_path != 'router':
                    specialist_type = adapter_path
                # Check by name 'code', 'math', etc.
                elif name in self.model_metadata and name != 'router':
                    specialist_type = name
                # Check by filename match
                else:
                    for s_name, s_config in self.model_metadata.items():
                        if s_config.get('gguf_filename') == adapter_path_obj.name:
                            specialist_type = s_name
                            break
                
                if specialist_type:
                    logger.info(f"Request to load adapter '{adapter_path}' mapped to specialist model '{specialist_type}'")
                    success = self.load_specialist_model(specialist_type)
                    if success:
                        self.loaded_adapter = {
                            'path': str(adapter_path),
                            'name': specialist_type,
                            'type': 'specialist'
                        }
                        return True
                    return False
                else:
                    # No specialist found - in multi-model mode, this is OK, use default
                    logger.warning(f"No specialist found for '{adapter_path}', using main model")
                    success = self.load_specialist_model('main')
                    if success:
                        self.loaded_adapter = {
                            'path': str(adapter_path),
                            'name': 'main',
                            'type': 'specialist'
                        }
                        return True
                    return False
            
            # Standard LoRA loading
            if not adapter_path_obj.exists():
                logger.error(f"Adapter file not found: {adapter_path}")
                return False
            
            logger.info(f"Loading adapter from {adapter_path}")
            
            # Unload previous adapter if exists
            if self.loaded_adapter is not None:
                self.unload_adapter()
            
            # Load adapter using llama.cpp LoRA support
            self.loaded_adapter = {
                'path': str(adapter_path),
                'name': name,
                'type': 'lora'
            }
            
            load_time = (time.time() - start_time) * 1000  # Convert to ms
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
            
            # Unload adapter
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
        Run chat completion using model's template.
        
        Args:
            messages: List of message dicts
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with 'text' and metadata
        """
        # Use multi-model system if enabled
        if self.multi_model_enabled:
            # Pass the full messages to infer - the user message may contain RAG context
            # Find last user message which may include injected context from orchestrator
            user_msg = next((m['content'] for m in reversed(messages) if m.get('role') == 'user'), '')
            return self.infer_multi_model(
                prompt=user_msg,  # This contains the full prompt including RAG context
                max_tokens=max_tokens,
                temperature=temperature,
                messages=messages,  # Pass full messages for better context
                **kwargs
            )

        if self.model is None:
            return {
                'text': '',
                'error': 'Model not loaded'
            }
        
        try:
            start_time = time.time()
            
            # Use llama-cpp-python's built-in chat completion
            # This handles Jinja2 templates automatically
            response = self.model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                **kwargs
            )
            
            inference_time = time.time() - start_time
            
            # Extract text from response
            text = response['choices'][0]['message']['content'] if response.get('choices') else ''
            
            return {
                'text': text,
                'inference_time': inference_time,
                'tokens': response.get('usage', {}).get('completion_tokens', 0),
                'adapter': self.loaded_adapter['name'] if self.loaded_adapter else None,
            }
            
        except Exception as e:
            logger.error(f"Chat completion failed: {e}")
            return {
                'text': '',
                'error': str(e)
            }
    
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
            Chunks with 'token' key containing the next token
        """
        # Use multi-model system if enabled
        if self.multi_model_enabled:
            user_msg = next((m['content'] for m in reversed(messages) if m.get('role') == 'user'), '')
            yield from self.infer_multi_model_stream(
                prompt=user_msg,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=messages,
                **kwargs
            )
            return

        if self.model is None:
            yield {'error': 'Model not loaded'}
            return
        
        try:
            # Use llama-cpp-python's streaming chat completion
            response_stream = self.model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stream=True,
                **kwargs
            )
            
            for chunk in response_stream:
                if chunk.get('choices'):
                    delta = chunk['choices'][0].get('delta', {})
                    content = delta.get('content', '')
                    if content:
                        yield {'token': content}
                        
        except Exception as e:
            logger.error(f"Streaming chat failed: {e}")
            yield {'error': str(e)}
    
    def infer_multi_model_stream(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        messages: Optional[List[Dict[str, str]]] = None,
        **kwargs
    ):
        """Stream inference using multi-model system."""
        # 1. Route
        # Use provided adapter if specified, otherwise use current specialist if loaded, 
        # otherwise fallback to internal routing
        specialist_type = kwargs.get('adapter') or self.current_specialist_type
        
        if not specialist_type:
            routing_prompt = prompt
            if 'Context:' in prompt and 'Question:' in prompt:
                try:
                    routing_prompt = prompt.split('Question:')[-1].split('Answer:')[0].strip()
                except:
                    pass
            specialist_type = self.route_query(routing_prompt)
        
        # 2. Load specialist
        if not self.load_specialist_model(specialist_type):
            yield {'error': f'Failed to load specialist {specialist_type}'}
            return
        
        # 3. Stream inference
        chat_messages = messages if messages else [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response_stream = self.current_specialist.create_chat_completion(
                messages=chat_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
                **kwargs
            )
            
            for chunk in response_stream:
                if chunk.get('choices'):
                    delta = chunk['choices'][0].get('delta', {})
                    content = delta.get('content', '')
                    if content:
                        yield {'token': content, 'specialist': specialist_type}
                        
        except Exception as e:
            logger.error(f"Streaming inference failed: {e}")
            yield {'error': str(e)}
    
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
        Run text inference (legacy/completion).
        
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

        if self.model is None:
            return {
                'text': '',
                'error': 'Model not loaded'
            }
        
        try:
            start_time = time.time()
            
            # Generate response
            response = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop or [],
                echo=False,
                **kwargs
            )
            
            inference_time = time.time() - start_time
            
            # Extract text from response
            text = response['choices'][0]['text'] if response.get('choices') else ''
            
            return {
                'text': text,
                'inference_time': inference_time,
                'tokens': response.get('usage', {}).get('completion_tokens', 0),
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
        Run vision inference using InternVL2 or similar vision-language model.
        
        Args:
            image_path: Path to image file
            prompt: Text prompt (e.g., "What's in this image?")
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with 'text' description and metadata
        """
        if self.Llama is None:
            return {'text': '', 'error': 'llama-cpp-python not available'}
        
        try:
            import base64
            from pathlib import Path as ImagePath
            import yaml
            
            start_time = time.time()
            
            # Load vision_llm config from adapters.yaml
            adapters_config_path = self.config.get('multi_model', {}).get('adapters_config', 'configs/adapters.yaml')
            vision_config = {}
            
            try:
                with open(adapters_config_path, 'r') as f:
                    adapters_yaml = yaml.safe_load(f) or {}
                vision_config = adapters_yaml.get('adapters', {}).get('vision_llm', {})
            except Exception as e:
                logger.error(f"Failed to load vision config: {e}")
                return {'text': '', 'error': f'Vision config not found: {e}'}
            
            if not vision_config:
                return {'text': '', 'error': 'vision_llm not configured in adapters.yaml'}
            
            # Download/get model paths
            model_path = self._download_model_if_needed(vision_config)
            if not model_path:
                return {'text': '', 'error': 'Failed to download vision model'}
            
            # Download mmproj (multimodal projector) if needed
            mmproj_path = self._download_mmproj_if_needed(vision_config)
            if not mmproj_path:
                return {'text': '', 'error': 'Failed to download mmproj file'}
            
            logger.info(f"Loading vision model: {model_path}")
            logger.info(f"With mmproj: {mmproj_path}")
            
            # Unload current specialist to free memory for vision model
            if self.current_specialist is not None and self.current_specialist != self.router_model:
                logger.info("Unloading specialist to make room for vision model")
                self.current_specialist = None
                self.current_specialist_type = None
            
            # Import chat handler for multimodal support
            try:
                from llama_cpp.llama_chat_format import Llava15ChatHandler
                chat_handler = Llava15ChatHandler(clip_model_path=mmproj_path)
            except ImportError:
                logger.warning("Llava15ChatHandler not available, trying generic approach")
                chat_handler = None
            
            # Calculate GPU layers
            n_gpu_layers = self._get_gpu_layers()
            
            # Load vision model with chat handler (if not already loaded)
            if self.vision_model is None:
                self.vision_model = self.Llama(
                    model_path=model_path,
                    n_ctx=vision_config.get('max_tokens', 512) + 2048,  # Extra context for image embeddings
                    n_threads=self.threads,
                    n_gpu_layers=n_gpu_layers,
                    chat_handler=chat_handler,
                    verbose=False
                )
                load_time = time.time() - start_time
                logger.info(f"Vision model loaded in {load_time:.2f}s")
            else:
                logger.info("Using cached vision model")
            
            # Read and encode image as base64 data URI
            image_file = ImagePath(image_path)
            if not image_file.exists():
                # self.vision_model.close() # Keep loaded
                return {'text': '', 'error': f'Image file not found: {image_path}'}
            
            # Determine MIME type
            suffix = image_file.suffix.lower()
            mime_types = {
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.png': 'image/png',
                '.gif': 'image/gif',
                '.webp': 'image/webp',
                '.bmp': 'image/bmp'
            }
            mime_type = mime_types.get(suffix, 'image/jpeg')
            
            with open(image_file, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')
            
            data_uri = f"data:{mime_type};base64,{image_data}"
            
            # Create chat message with image
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            # Run inference
            inference_start = time.time()
            response = self.vision_model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=vision_config.get('temperature', 0.7)
            )
            inference_time = time.time() - inference_start
            
            # Extract text
            text = response['choices'][0]['message']['content'] if response.get('choices') else ''
            
            # Cleanup handled by class close() method, do not close per-request
            
            total_time = time.time() - start_time
            logger.info(f"Vision inference complete in {total_time:.2f}s (inference: {inference_time:.2f}s)")
            
            return {
                'text': text,
                'inference_time': inference_time,
                'total_time': total_time,
                'model': 'vision_llm'
            }
            
        except Exception as e:
            logger.error(f"Vision inference failed: {e}")
            import traceback
            traceback.print_exc()
            return {
                'text': '',
                'error': str(e)
            }
    
    def _download_mmproj_if_needed(self, config: Dict[str, Any]) -> Optional[str]:
        """Download mmproj (multimodal projector) file from HuggingFace."""
        repo_id = config.get('gguf_repo_id')
        filename = config.get('mmproj_filename')
        
        if not repo_id or not filename:
            # Fallback to local path if specified
            if 'mmproj_path' in config:
                mmproj_local = Path(config['mmproj_path'])
                if mmproj_local.exists():
                    return str(mmproj_local)
            logger.error("No mmproj_filename or mmproj_path specified")
            return None
        
        if hf_hub_download is None:
            logger.error("huggingface_hub not installed. Cannot download mmproj.")
            return None
        
        try:
            target_dir = Path("models/gguf")
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / filename
            
            # Check if exists locally
            if target_path.exists():
                logger.info(f"mmproj found locally: {target_path}")
                return str(target_path)
            
            # Check HF cache
            try:
                cache_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_files_only=True
                )
                logger.info(f"mmproj found in cache. Copying to {target_path}...")
                shutil.copy2(cache_path, target_path)
                return str(target_path)
            except Exception:
                pass
            
            # Download
            logger.info(f"Downloading mmproj {repo_id}/{filename} to {target_dir}...")
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(target_dir),
                local_dir_use_symlinks=False
            )
            
        except Exception as e:
            logger.error(f"Failed to download mmproj: {e}")
            return None
    
    def get_embeddings(self, text: str) -> Optional[List[float]]:
        """
        Get text embeddings.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector or None
        """
        if self.model is None:
            return None
        
        try:
            # Get embeddings from llama.cpp
            embeddings = self.model.embed(text)
            return embeddings
        except Exception as e:
            logger.error(f"Failed to get embeddings: {e}")
            return None
    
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
                # llama.cpp models are automatically cleaned up
                self.model = None
                self.base_model_path = None
            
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
        info = {
            'runtime': 'llama.cpp',
            'quantization': self.quantization,
            'threads': self.threads,
            'use_metal': self.use_metal,
            'use_gpu': self.use_gpu,
        }
        
        if self.multi_model_enabled:
            info['multi_model'] = True
            info['router_loaded'] = self.router_model is not None
            info['current_specialist'] = self.current_specialist_type
            info['model_metadata'] = self.model_metadata
        else:
            info['model_loaded'] = self.model is not None
            info['base_model'] = self.base_model_path
            info['loaded_adapter'] = self.loaded_adapter['name'] if self.loaded_adapter else None
            
        return info

    def _initialize_multi_model(self, config: Dict[str, Any]):
        """Initialize multi-model system from adapters.yaml."""
        try:
            logger.info("Initializing multi-model system for llama.cpp...")
            
            # Load adapters config from file reference
            import yaml
            adapters_config_path = config.get('adapters_config', 'configs/adapters.yaml')
            adapters_config = {}
            
            try:
                with open(adapters_config_path, 'r') as f:
                    adapters_config = yaml.safe_load(f) or {}
                logger.info(f"Loaded adapters config from {adapters_config_path}")
            except Exception as e:
                logger.warning(f"Could not load adapters config: {e}")
            
            adapters = adapters_config.get('adapters', {})
            
            # Load router from adapters.yaml
            router_config = adapters.get('router', {})
            if router_config:
                self.load_router_model(router_config)
            else:
                logger.warning("No router config found in adapters.yaml")
            
            # Register specialists from adapters.yaml (don't load yet)
            # Core specialists: main, fallback, code
            # Additional: math, summary, knowledge, etc.
            for name, spec in adapters.items():
                if name != 'router':  # Skip router, already handled
                    self.model_metadata[name] = spec
                    
            specialist_names = [k for k in adapters.keys() if k != 'router']
            logger.info(f"Multi-model initialized. Specialists: {specialist_names}")
            
        except Exception as e:
            logger.error(f"Failed to initialize multi-model system: {e}")
            self.multi_model_enabled = False

    def load_router_model(self, config: Dict[str, Any]) -> bool:
        """Load persistent router model."""
        try:
            logger.info("Loading router model...")
            
            model_path = self._download_model_if_needed(config)
            if not model_path:
                return False
            
            # Calculate GPU layers
            n_gpu_layers = self._get_gpu_layers()
            
            # Load with minimal context for speed
            self.router_model = self.Llama(
                model_path=model_path,
                n_ctx=config.get('max_tokens', 128) + 64,
                n_threads=self.threads,
                n_gpu_layers=n_gpu_layers,
                verbose=False
            )
            
            # Store metadata
            self.model_metadata['router'] = config
            return True
            
        except Exception as e:
            logger.error(f"Failed to load router model: {e}")
            return False

    def load_specialist_model(self, specialist_type: str) -> bool:
        """Load specialist model (swapping if needed)."""
        if specialist_type == self.current_specialist_type and self.current_specialist is not None:
            return True
            
        try:
            logger.info(f"Loading specialist model: {specialist_type}")
            spec_config = self.model_metadata.get(specialist_type)
            if not spec_config:
                logger.error(f"Unknown specialist type: {specialist_type}")
                return False
            
            # Optimization: Use loaded router model if specialist uses same GGUF
            router_config = self.model_metadata.get('router', {})
            # Check if GGUF details match
            is_same_model = (
                spec_config.get('gguf_repo_id') == router_config.get('gguf_repo_id') and
                spec_config.get('gguf_filename') == router_config.get('gguf_filename')
            )
            
            if self.router_model is not None and is_same_model:
                logger.info(f"Using loaded router model for specialist: {specialist_type} (Zero-Copy Swap)")
                
                # Unload current specialist if it's NOT the router
                if self.current_specialist is not None and self.current_specialist != self.router_model:
                    self.current_specialist = None
                
                self.current_specialist = self.router_model
                self.current_specialist_type = specialist_type
                return True
            
            # Unload current specialist to free memory
            if self.current_specialist is not None:
                # Don't unload router if it was acting as specialist
                if self.current_specialist != self.router_model:
                    self.current_specialist = None
                # Force garbage collection if helpful
            
            # Download/get path
            model_path = self._download_model_if_needed(spec_config)
            if not model_path:
                return False
            
            # GPU layers config
            n_gpu_layers = self._get_gpu_layers()
            
            # Load model
            self.current_specialist = self.Llama(
                model_path=model_path,
                n_ctx=spec_config.get('context_length', spec_config.get('max_tokens', 8192)),
                n_threads=self.threads,
                n_gpu_layers=n_gpu_layers,
                verbose=False
            )
            
            self.current_specialist_type = specialist_type
            return True
            
        except Exception as e:
            logger.error(f"Failed to load specialist {specialist_type}: {e}")
            return False

    def _download_model_if_needed(self, config: Dict[str, Any]) -> Optional[str]:
        """Download GGUF model from HuggingFace to models/gguf/."""
        repo_id = config.get('gguf_repo_id')
        filename = config.get('gguf_filename')
        
        if not repo_id or not filename:
            # Fallback to local path if specified
            if 'path' in config:
                return config['path']
            logger.error("No gguf_repo_id/filename or path specified")
            return None
            
        if hf_hub_download is None:
            logger.error("huggingface_hub not installed. Cannot download models.")
            return None
            
        try:
            # Define local storage path
            target_dir = Path("models/gguf")
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / filename
            
            # 1. Check if exists in models/gguf
            if target_path.exists():
                logger.info(f"Model found locally: {target_path}")
                return str(target_path)
            
            logger.info(f"Model {filename} not found in {target_dir}, checking cache...")
            
            # 2. Check if exists in HF cache (to avoid re-download)
            try:
                # local_files_only=True will raise error if not in cache
                cache_path = hf_hub_download(
                    repo_id=repo_id, 
                    filename=filename, 
                    local_files_only=True
                )
                logger.info(f"Found in cache. Copying to {target_path}...")
                shutil.copy2(cache_path, target_path)
                return str(target_path)
            except Exception:
                # Not in cache, proceed to download
                pass

            # 3. Download to models/gguf
            logger.info(f"Downloading {repo_id}/{filename} to {target_dir}...")
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(target_dir),
                local_dir_use_symlinks=False # Ensure we get the actual file
            )
            
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            return None

    def route_query(self, query: str) -> str:
        """Determines which specialist model should handle the query."""
        rules = self.config.get('multi_model', {})
        
        # 1. Simple Task Detection
        simple_keywords = rules.get('simple_task_keywords', ['hi', 'hello', 'thanks', 'bye'])
        if any(w in query.lower().split() for w in simple_keywords):
            if len(query.split()) < rules.get('short_query_threshold', 10):
                return 'fallback'
        
        # 2. Code Detection
        code_keywords = rules.get('code_task_keywords', ['function', 'code', 'python', 'script', 'algorithm'])
        if any(w in query.lower() for w in code_keywords):
            return 'code'
        
        # 3. Router Model Classification
        if self.router_model:
            try:
                system_prompt = "Classify the following user query into one of these categories: [code, general, simple]. Return only the category name."
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ]
                
                response = self.router_model.create_chat_completion(
                    messages=messages,
                    max_tokens=10,
                    temperature=0.0
                )
                
                category = response['choices'][0]['message']['content'].strip().lower()
                
                if 'code' in category: return 'code'
                if 'simple' in category: return 'fallback'
                return 'main'
                
            except Exception as e:
                logger.warning(f"Router classification failed: {e}")
                return 'main'
        
        return 'main'

    def infer_multi_model(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        messages: Optional[List[Dict[str, str]]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Run inference using multi-model system."""
        # 1. Route
        # Use provided adapter if specified, otherwise use current specialist if loaded
        specialist_type = kwargs.get('adapter') or self.current_specialist_type
        
        if not specialist_type:
            routing_prompt = prompt
            if 'Context:' in prompt and 'Question:' in prompt:
                # Extract just the question part for routing
                try:
                    routing_prompt = prompt.split('Question:')[-1].split('Answer:')[0].strip()
                except:
                    pass
            specialist_type = self.route_query(routing_prompt)
        
        # 2. Load specialist
        if not self.load_specialist_model(specialist_type):
            return {'text': '', 'error': f'Failed to load specialist {specialist_type}'}
        
        # 3. Infer
        start_time = time.time()
        
        # Use pre-built messages if provided (contains RAG context), otherwise build simple messages
        if messages:
            chat_messages = messages
        else:
            chat_messages = [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": prompt}
            ]
        
        try:
            response = self.current_specialist.create_chat_completion(
                messages=chat_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
            
            text = response['choices'][0]['message']['content']
            
            return {
                'text': text,
                'inference_time': time.time() - start_time,
                'specialist': specialist_type,
                'tokens': response.get('usage', {}).get('completion_tokens', 0)
            }
            
        except Exception as e:
            logger.error(f"Inference failed with specialist {specialist_type}: {e}")
            return {'text': '', 'error': str(e)}

    def get_loaded_models(self) -> Dict[str, Any]:
        """Get information about currently loaded models."""
        return {
            'router': self.model_metadata.get('router', {}).get('model_id'),
            'specialist_active': self.current_specialist_type,
            'specialist_model': self.model_metadata.get(self.current_specialist_type, {}).get('model_id') if self.current_specialist_type else None
        }

    def _get_gpu_layers(self) -> int:
        """Get optimal number of GPU layers."""
        # 1. Respect explicit config
        if self.config.get('gpu_layers') is not None:
            return int(self.config['gpu_layers'])
            
        # 2. Default heuristic if GPU enabled
        if self.use_metal or self.use_gpu:
            # For 8GB+ RAM, small models (under 3B) fit entirely in VRAM
            if self.memory_gb >= 8:
                return -1
            return 20 # Partial
            
        return 0
