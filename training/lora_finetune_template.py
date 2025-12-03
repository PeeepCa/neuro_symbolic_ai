"""Generic LoRA fine-tuning template for any HuggingFace model."""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from datasets import load_dataset
import yaml
import argparse
from pathlib import Path
from utils.logging import setup_logging, get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def prepare_dataset(data_path: str, tokenizer, max_length: int = 512):
    """
    Prepare dataset for training.
    
    Args:
        data_path: Path to JSONL dataset
        tokenizer: Tokenizer instance
        max_length: Maximum sequence length
    
    Returns:
        Tokenized dataset
    """
    # Load dataset
    dataset = load_dataset('json', data_files=data_path, split='train')
    
    def tokenize_function(examples):
        """Tokenize examples."""
        # Combine instruction, input, and output
        texts = []
        for instruction, input_text, output in zip(
            examples.get('instruction', ['']*len(examples['input'])),
            examples['input'],
            examples['output']
        ):
            if instruction:
                text = f"{instruction}\n\nInput: {input_text}\n\nOutput: {output}"
            else:
                text = f"Input: {input_text}\n\nOutput: {output}"
            texts.append(text)
        
        return tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding='max_length'
        )
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    return tokenized_dataset


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Fine-tune a model with LoRA')
    parser.add_argument('--model', type=str, required=True, help='Model name or path')
    parser.add_argument('--data', type=str, required=True, help='Path to training data (JSONL)')
    parser.add_argument('--output', type=str, default='training/checkpoints', help='Output directory')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--lora_r', type=int, default=8, help='LoRA r parameter')
    parser.add_argument('--lora_alpha', type=int, default=16, help='LoRA alpha parameter')
    parser.add_argument('--device', type=str, default='auto', help='Device (auto/mps/cuda/cpu)')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(level="INFO")
    
    # Load config
    config = load_config()
    training_config = config['training']
    
    # Determine device
    if args.device == 'auto':
        if torch.backends.mps.is_available():
            device = 'mps'
        elif torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'
    else:
        device = args.device
    
    logger.info(f"Using device: {device}")
    logger.info(f"Loading model: {args.model}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if device != 'cpu' else torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=training_config['lora']['lora_dropout'],
        target_modules=training_config['lora']['target_modules'],
        bias=training_config['lora']['bias'],
        task_type=TaskType.CAUSAL_LM
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Prepare dataset
    logger.info(f"Loading dataset: {args.data}")
    train_dataset = prepare_dataset(args.data, tokenizer)
    
    # Training arguments
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=training_config['hyperparameters']['gradient_accumulation_steps'],
        learning_rate=args.learning_rate,
        warmup_steps=training_config['hyperparameters']['warmup_steps'],
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        fp16=device == 'cuda',
        logging_dir=str(output_dir / 'logs'),
        report_to='none',
        remove_unused_columns=False,
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Save model
    logger.info(f"Saving model to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
