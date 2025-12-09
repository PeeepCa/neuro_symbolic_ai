"""Information extraction service using Flan-T5-small."""

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from typing import Optional, List, Dict
import yaml
from utils.logging import get_logger
from utils.init_performance import clear_gpu_cache, optimize_model_for_inference

logger = get_logger(__name__)


class ExtractionService:
    """Service for information extraction using Flan-T5-small."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the extraction service.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.model_config = self.config['models']['extractor']
        self.device = self._get_device()
        self.model = None
        self.tokenizer = None
        
        logger.info("ExtractionService initialized")
    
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
        """Load the Flan-T5-small model and tokenizer."""
        if self.model is not None:
            logger.info("Model already loaded")
            return
        
        try:
            import platform
            model_name = self.model_config['name']
            logger.info(f"Loading extraction model: {model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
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
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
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
    
    def extract_entities(
        self,
        text: str,
        entity_types: Optional[List[str]] = None
    ) -> Dict[str, List[str]]:
        """
        Extract named entities from text.
        
        Args:
            text: Input text
            entity_types: Types of entities to extract (e.g., ['person', 'organization', 'location'])
                         If None, extracts all common entity types
        
        Returns:
            Dictionary mapping entity types to lists of extracted entities
        """
        if self.model is None:
            self.load_model()
        
        if entity_types is None:
            entity_types = ['person', 'organization', 'location', 'date', 'event']
        
        results = {}
        
        for entity_type in entity_types:
            prompt = f"Extract all {entity_type} entities from the following text: {text}"
            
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
                        max_new_tokens=128,
                        num_beams=4,
                        early_stopping=True
                    )
                
                extracted = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Parse comma-separated entities
                entities = [e.strip() for e in extracted.split(',') if e.strip()]
                results[entity_type] = entities
                
            except Exception as e:
                logger.error(f"Error extracting {entity_type} entities: {e}")
                results[entity_type] = []
        
        logger.info(f"Extracted entities: {results}")
        return results
    
    def answer_question(
        self,
        question: str,
        context: str,
        max_length: Optional[int] = None
    ) -> str:
        """
        Answer a question based on given context.
        
        Args:
            question: Question to answer
            context: Context containing the answer
            max_length: Maximum length of answer
        
        Returns:
            Answer to the question
        """
        if self.model is None:
            self.load_model()
        
        if max_length is None:
            max_length = self.model_config.get('max_length', 512)
        
        prompt = f"question: {question} context: {context}"
        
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
                    max_new_tokens=128,  # Reduced from max_length for faster inference
                    num_beams=4,
                    early_stopping=True
                )
            
            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            logger.info(f"Answered question: {question[:50]}...")
            return answer
        
        except Exception as e:
            logger.error(f"Error answering question: {e}")
            raise
    
    def extract_key_info(
        self,
        text: str,
        info_type: str
    ) -> str:
        """
        Extract specific type of information from text.
        
        Args:
            text: Input text
            info_type: Type of information to extract (e.g., 'main topic', 'key points', 'conclusion')
        
        Returns:
            Extracted information
        """
        if self.model is None:
            self.load_model()
        
        prompt = f"Extract the {info_type} from the following text: {text}"
        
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
                    num_beams=4,
                    early_stopping=True
                )
            
            extracted = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            logger.info(f"Extracted {info_type}")
            return extracted
        
        except Exception as e:
            logger.error(f"Error extracting {info_type}: {e}")
            raise
    
    def classify_text(
        self,
        text: str,
        categories: List[str]
    ) -> str:
        """
        Classify text into one of the given categories.
        
        Args:
            text: Text to classify
            categories: List of possible categories
        
        Returns:
            Predicted category
        """
        if self.model is None:
            self.load_model()
        
        categories_str = ", ".join(categories)
        prompt = f"Classify the following text into one of these categories: {categories_str}. Text: {text}"
        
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
                    max_new_tokens=32,
                    num_beams=4,
                    early_stopping=True
                )
            
            category = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            logger.info(f"Classified text as: {category}")
            return category
        
        except Exception as e:
            logger.error(f"Error classifying text: {e}")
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
def extract_entities(text: str, config_path: str = "config.yaml") -> Dict[str, List[str]]:
    """Quick entity extraction function."""
    service = ExtractionService(config_path)
    return service.extract_entities(text)


def answer_question(question: str, context: str, config_path: str = "config.yaml") -> str:
    """Quick question answering function."""
    service = ExtractionService(config_path)
    return service.answer_question(question, context)
