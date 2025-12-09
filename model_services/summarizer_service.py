"""Summarization service using Phi-1.5 model."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional, List
import yaml
from pathlib import Path
from utils.logging import get_logger
from utils.init_performance import clear_gpu_cache, optimize_model_for_inference

logger = get_logger(__name__)


class SummarizerService:
    """Service for text summarization using Phi-1.5."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the summarizer service.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.model_config = self.config['models']['summarizer']
        self.device = self._get_device()
        self.model = None
        self.tokenizer = None
        
        logger.info("SummarizerService initialized")
    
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
        """Load the Phi-1.5 model and tokenizer."""
        if self.model is not None:
            logger.info("Model already loaded")
            return
        
        try:
            import platform
            model_name = self.model_config['name']
            logger.info(f"Loading summarizer model: {model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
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
                'trust_remote_code': True,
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
    
    def summarize(
        self,
        text: str,
        max_length: Optional[int] = None,
        min_length: Optional[int] = 50,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> str:
        """
        Summarize the given text.
        
        Args:
            text: Text to summarize
            max_length: Maximum length of summary (in tokens)
            min_length: Minimum length of summary (in tokens)
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
        
        Returns:
            Summarized text
        """
        if self.model is None:
            self.load_model()
        
        if max_length is None:
            max_length = self.model_config.get('max_length', 1024)
        
        # Create prompt
        prompt = f"""Summarize the following text concisely:

Text: {text}

Summary:"""
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)
            
            # Generate summary
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=256,  # Reduced from max_length for faster inference
                    min_new_tokens=30,   # Reduced from 50 for flexibility
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode output
            full_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract summary (remove prompt)
            summary = full_output.split("Summary:")[-1].strip()
            
            logger.info(f"Generated summary of length {len(summary)}")
            return summary
        
        except Exception as e:
            logger.error(f"Error during summarization: {e}")
            raise
    
    def batch_summarize(
        self,
        texts: List[str],
        max_length: Optional[int] = None,
        **kwargs
    ) -> List[str]:
        """
        Summarize multiple texts in batch.
        
        Args:
            texts: List of texts to summarize
            max_length: Maximum length of each summary
            **kwargs: Additional arguments passed to summarize()
        
        Returns:
            List of summaries
        """
        summaries = []
        
        for i, text in enumerate(texts):
            logger.info(f"Summarizing text {i+1}/{len(texts)}")
            summary = self.summarize(text, max_length=max_length, **kwargs)
            summaries.append(summary)
        
        return summaries
    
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


# Convenience function for quick summarization
def summarize_text(text: str, config_path: str = "config.yaml") -> str:
    """
    Quick summarization function.
    
    Args:
        text: Text to summarize
        config_path: Path to configuration file
    
    Returns:
        Summarized text
    """
    service = SummarizerService(config_path)
    return service.summarize(text)
