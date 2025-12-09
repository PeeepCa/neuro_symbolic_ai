"""Mathematical reasoning service using Phi-1.5 (math-tuned)."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional, Dict
import yaml
import re
from utils.logging import get_logger
from utils.init_performance import clear_gpu_cache, optimize_model_for_inference

logger = get_logger(__name__)


class MathService:
    """Service for mathematical reasoning using Phi-1.5."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the math service.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.model_config = self.config['models']['math']
        self.device = self._get_device()
        self.model = None
        self.tokenizer = None
        
        logger.info("MathService initialized")
    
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
            logger.info(f"Loading math model: {model_name}")
            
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
    
    def solve_problem(
        self,
        problem: str,
        show_steps: bool = True,
        max_length: Optional[int] = None,
        temperature: float = 0.3
    ) -> Dict[str, str]:
        """
        Solve a mathematical problem.
        
        Args:
            problem: Mathematical problem statement
            show_steps: Whether to show step-by-step solution
            max_length: Maximum length of solution
            temperature: Sampling temperature
        
        Returns:
            Dictionary with 'solution' and optionally 'steps'
        """
        if self.model is None:
            self.load_model()
        
        if max_length is None:
            max_length = self.model_config.get('max_length', 2048)
        
        # Create prompt
        if show_steps:
            prompt = f"""Solve the following math problem step by step:

Problem: {problem}

Solution:
Let's solve this step by step:
"""
        else:
            prompt = f"""Solve the following math problem:

Problem: {problem}

Answer:"""
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024
            ).to(self.device)
            
            # Generate solution
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=384,  # Reduced from max_length for faster inference
                    temperature=temperature,
                    top_p=0.95,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode output
            full_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract solution
            if show_steps:
                solution_text = full_output.split("Solution:")[-1].strip()
            else:
                solution_text = full_output.split("Answer:")[-1].strip()
            
            # Try to extract final answer
            answer_match = re.search(r'(?:answer|result|solution)(?:\s+is)?:?\s*([^\n]+)', 
                                   solution_text, re.IGNORECASE)
            
            result = {
                'solution': solution_text,
                'problem': problem
            }
            
            if answer_match:
                result['final_answer'] = answer_match.group(1).strip()
            
            logger.info(f"Solved math problem")
            return result
        
        except Exception as e:
            logger.error(f"Error during math problem solving: {e}")
            raise
    
    def verify_solution(
        self,
        problem: str,
        proposed_solution: str
    ) -> Dict[str, any]:
        """
        Verify a proposed solution to a math problem.
        
        Args:
            problem: Mathematical problem statement
            proposed_solution: Proposed solution to verify
        
        Returns:
            Dictionary with verification result
        """
        if self.model is None:
            self.load_model()
        
        prompt = f"""Verify if the following solution is correct:

Problem: {problem}

Proposed Solution: {proposed_solution}

Is this solution correct? Explain why or why not.

Verification:"""
        
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.3,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            full_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            verification = full_output.split("Verification:")[-1].strip()
            
            # Try to determine if correct
            is_correct = None
            if re.search(r'\b(correct|yes|right)\b', verification.lower()):
                is_correct = True
            elif re.search(r'\b(incorrect|no|wrong)\b', verification.lower()):
                is_correct = False
            
            return {
                'verification': verification,
                'is_correct': is_correct,
                'problem': problem,
                'proposed_solution': proposed_solution
            }
        
        except Exception as e:
            logger.error(f"Error during solution verification: {e}")
            raise
    
    def simplify_expression(
        self,
        expression: str
    ) -> str:
        """
        Simplify a mathematical expression.
        
        Args:
            expression: Mathematical expression to simplify
        
        Returns:
            Simplified expression
        """
        if self.model is None:
            self.load_model()
        
        prompt = f"""Simplify the following mathematical expression:

Expression: {expression}

Simplified form:"""
        
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.2,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            full_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            simplified = full_output.split("Simplified form:")[-1].strip()
            
            logger.info(f"Simplified expression: {expression} -> {simplified}")
            return simplified
        
        except Exception as e:
            logger.error(f"Error during expression simplification: {e}")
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


# Convenience function
def solve_math_problem(problem: str, config_path: str = "config.yaml") -> Dict[str, str]:
    """Quick math problem solving function."""
    service = MathService(config_path)
    return service.solve_problem(problem)
