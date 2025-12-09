"""Code generation and completion service using StarCoder2."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional, List
import yaml
from utils.logging import get_logger
from utils.init_performance import clear_gpu_cache, optimize_model_for_inference

logger = get_logger(__name__)


class CodeService:
    """Service for code generation and completion using StarCoder2."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the code service.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.model_config = self.config['models']['coder']
        self.device = self._get_device()
        self.model = None
        self.tokenizer = None
        
        logger.info("CodeService initialized")
    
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
            logger.warning(f"Requested device '{device_config}' not available, using CPU")
            return 'cpu'
    
    def load_model(self) -> None:
        """Load the StarCoder2 model and tokenizer."""
        if self.model is not None:
            logger.info("Model already loaded")
            return
        
        try:
            import platform
            model_name = self.model_config['name']
            logger.info(f"Loading code model: {model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Set pad token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Check if quantization is enabled
            load_in_8bit = self.model_config.get('load_in_8bit', False)
            
            # Disable 8-bit quantization on macOS (no CUDA support)
            if load_in_8bit and platform.system() == 'Darwin':
                logger.warning("8-bit quantization requires CUDA and is not supported on macOS. Disabling quantization.")
                load_in_8bit = False
            
            model_kwargs = {
                'low_cpu_mem_usage': True
            }
            
            if load_in_8bit:
                model_kwargs['load_in_8bit'] = True
                logger.info("Loading model with 8-bit quantization")
            else:
                model_kwargs['torch_dtype'] = torch.float16 if self.device != 'cpu' else torch.float32
            
            # Load model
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
            
            logger.info(f"Model loaded successfully on {self.device}")
        
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def generate_code(
        self,
        prompt: str,
        language: Optional[str] = None,
        max_length: Optional[int] = None,
        temperature: float = 0.2,
        top_p: float = 0.95,
        num_return_sequences: int = 1
    ) -> str:
        """
        Generate code from a natural language prompt.
        
        Args:
            prompt: Natural language description of desired code
            language: Programming language (optional, can be inferred)
            max_length: Maximum length of generated code
            temperature: Sampling temperature (lower = more deterministic)
            top_p: Nucleus sampling parameter
            num_return_sequences: Number of code samples to generate
        
        Returns:
            Generated code
        """
        if self.model is None:
            self.load_model()
        
        if max_length is None:
            max_length = self.model_config.get('max_length', 4096)
        
        # Format prompt
        if language:
            formatted_prompt = f"# Language: {language}\n# Task: {prompt}\n\n"
        else:
            formatted_prompt = f"# Task: {prompt}\n\n"
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)
            
            # Generate code
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,  # Reduced from max_length for faster inference
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    num_return_sequences=num_return_sequences,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode output
            if num_return_sequences == 1:
                code = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                # Remove prompt from output
                code = code[len(formatted_prompt):].strip()
                logger.info(f"Generated code of length {len(code)}")
                return code
            else:
                codes = [
                    self.tokenizer.decode(output, skip_special_tokens=True)[len(formatted_prompt):].strip()
                    for output in outputs
                ]
                return codes
        
        except Exception as e:
            logger.error(f"Error during code generation: {e}")
            raise
    
    def complete_code(
        self,
        code_prefix: str,
        max_length: Optional[int] = 512,
        temperature: float = 0.2,
        top_p: float = 0.95
    ) -> str:
        """
        Complete partially written code.
        
        Args:
            code_prefix: Existing code to complete
            max_length: Maximum length of completion
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
        
        Returns:
            Completed code
        """
        if self.model is None:
            self.load_model()
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                code_prefix,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)
            
            # Generate completion
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=256,  # Reduced from max_length for faster inference
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode output
            completed_code = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            logger.info(f"Completed code of length {len(completed_code)}")
            return completed_code
        
        except Exception as e:
            logger.error(f"Error during code completion: {e}")
            raise
    
    def explain_code(
        self,
        code: str,
        max_length: Optional[int] = 512
    ) -> str:
        """
        Generate an explanation for given code.
        
        Args:
            code: Code to explain
            max_length: Maximum length of explanation
        
        Returns:
            Code explanation
        """
        if self.model is None:
            self.load_model()
        
        prompt = f"""Explain what this code does:

```
{code}
```

Explanation:"""
        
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
                    max_new_tokens=256,  # Reduced from max_length for faster inference
                    temperature=0.3,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            full_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            explanation = full_output.split("Explanation:")[-1].strip()
            
            logger.info(f"Generated explanation of length {len(explanation)}")
            return explanation
        
        except Exception as e:
            logger.error(f"Error during code explanation: {e}")
            raise
    
    def unload_model(self) -> None:
        """Unload the model from memory."""
        if self.model is not None:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            
            if self.device == 'cuda':
                torch.cuda.empty_cache()
            elif self.device == 'mps':
                torch.mps.empty_cache()
            
            logger.info("Model unloaded from memory")


# Convenience functions
def generate_code(prompt: str, language: Optional[str] = None, config_path: str = "config.yaml") -> str:
    """Quick code generation function."""
    service = CodeService(config_path)
    return service.generate_code(prompt, language=language)


def complete_code(code_prefix: str, config_path: str = "config.yaml") -> str:
    """Quick code completion function."""
    service = CodeService(config_path)
    return service.complete_code(code_prefix)
