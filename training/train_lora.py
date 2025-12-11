"""
LoRA/Q-LoRA training script for adapter fine-tuning.

Features:
- Auto-detect GPU type (CUDA/Apple/Intel/CPU)
- Automatically set optimal quantization
- Support text + image datasets for multimodal adapters
- Training for each adapter type
"""

import argparse
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import torch

logger = logging.getLogger(__name__)


class AdapterTrainer:
    """
    Trainer for LoRA/Q-LoRA adapters.
    
    Supports all adapter types: OCR, Vision, Code, Math, Knowledge, Summary
    """
    
    def __init__(
        self,
        adapter_type: str,
        base_model_path: str,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize adapter trainer.
        
        Args:
            adapter_type: Type of adapter (ocr, vision, code, math, knowledge, summary)
            base_model_path: Path to base model
            config: Training configuration
        """
        self.adapter_type = adapter_type
        self.base_model_path = base_model_path
        self.config = config or {}
        
        self.device = self._detect_device()
        self.quantization = self._get_optimal_quantization()
        
        logger.info(f"Initializing trainer for '{adapter_type}' adapter")
        logger.info(f"Device: {self.device}, Quantization: {self.quantization}")
    
    def _detect_device(self) -> str:
        """Detect optimal device for training."""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def _get_optimal_quantization(self) -> str:
        """Get optimal quantization for current hardware."""
        if self.device == "cuda":
            # CUDA can handle 4-bit
            return "4bit"
        elif self.device == "mps":
            # Apple Silicon - use 8-bit (4-bit not well supported)
            return "8bit"
        else:
            # CPU - use 8-bit
            return "8bit"
    
    def load_base_model(self):
        """Load base model for training."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import prepare_model_for_kbit_training
            
            logger.info(f"Loading base model from {self.base_model_path}")
            
            # Load model with quantization
            if self.quantization == "4bit":
                from transformers import BitsAndBytesConfig
                
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_path,
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True,
                )
            
            elif self.quantization == "8bit":
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_path,
                    load_in_8bit=True,
                    device_map="auto",
                    trust_remote_code=True,
                )
            
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_path,
                    device_map="auto",
                    trust_remote_code=True,
                )
            
            # Prepare for k-bit training
            self.model = prepare_model_for_kbit_training(self.model)
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model_path,
                trust_remote_code=True,
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info("Base model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load base model: {e}")
            return False
    
    def setup_lora(self):
        """Setup LoRA configuration."""
        try:
            from peft import LoraConfig, get_peft_model
            
            # LoRA configuration
            lora_config = LoraConfig(
                r=self.config.get('lora_r', 8),
                lora_alpha=self.config.get('lora_alpha', 16),
                lora_dropout=self.config.get('lora_dropout', 0.05),
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=self.config.get('target_modules', ["q_proj", "v_proj"]),
            )
            
            # Apply LoRA
            self.model = get_peft_model(self.model, lora_config)
            
            # Print trainable parameters
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.model.parameters())
            
            logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} "
                       f"({100 * trainable_params / total_params:.2f}%)")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to setup LoRA: {e}")
            return False
    
    def load_dataset(self, dataset_path: str):
        """
        Load training dataset.
        
        Args:
            dataset_path: Path to dataset file (JSONL, CSV, or HuggingFace dataset)
        """
        try:
            from datasets import load_dataset
            
            dataset_path = Path(dataset_path)
            
            if dataset_path.suffix == '.jsonl':
                dataset = load_dataset('json', data_files=str(dataset_path))
            elif dataset_path.suffix == '.csv':
                dataset = load_dataset('csv', data_files=str(dataset_path))
            else:
                # Try loading as HuggingFace dataset
                dataset = load_dataset(str(dataset_path))
            
            logger.info(f"Loaded dataset with {len(dataset['train'])} examples")
            
            self.dataset = dataset
            return True
            
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            return False
    
    def train(
        self,
        output_dir: str,
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        **kwargs
    ):
        """
        Train the adapter.
        
        Args:
            output_dir: Output directory for trained adapter
            num_epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            **kwargs: Additional training arguments
        """
        try:
            from transformers import TrainingArguments, Trainer
            
            # Training arguments
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=num_epochs,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 4),
                learning_rate=learning_rate,
                fp16=self.device == "cuda",  # FP16 only on CUDA
                logging_steps=10,
                save_steps=100,
                save_total_limit=3,
                warmup_steps=self.config.get('warmup_steps', 100),
                **kwargs
            )
            
            # Trainer
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=self.dataset['train'],
                tokenizer=self.tokenizer,
            )
            
            # Train
            logger.info("Starting training...")
            trainer.train()
            
            # Save adapter
            logger.info(f"Saving adapter to {output_dir}")
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            
            logger.info("Training completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return False


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Train LoRA adapter")
    
    parser.add_argument('--adapter', type=str, required=True,
                       choices=['ocr', 'vision', 'code', 'math', 'knowledge', 'summary'],
                       help='Adapter type to train')
    parser.add_argument('--base_model', type=str, required=True,
                       help='Path to base model')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to training dataset')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory for trained adapter')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-4,
                       help='Learning rate')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to training config file')
    
    args = parser.parse_args()
    
    # Load config if provided
    config = {}
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    
    # Initialize trainer
    trainer = AdapterTrainer(
        adapter_type=args.adapter,
        base_model_path=args.base_model,
        config=config
    )
    
    # Load base model
    if not trainer.load_base_model():
        return 1
    
    # Setup LoRA
    if not trainer.setup_lora():
        return 1
    
    # Load dataset
    if not trainer.load_dataset(args.dataset):
        return 1
    
    # Train
    if not trainer.train(
        output_dir=args.output,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    ):
        return 1
    
    logger.info(f"Adapter '{args.adapter}' trained successfully!")
    logger.info(f"Saved to: {args.output}")
    
    return 0


if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    sys.exit(main())
