"""Fine-tune the orchestrator model for better routing decisions."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.lora_finetune_template import main as train_main
import argparse


def main():
    """Fine-tune orchestrator with pre-configured settings."""
    parser = argparse.ArgumentParser(description='Fine-tune orchestrator model')
    parser.add_argument('--data', type=str, default='training/datasets/orchestrator.jsonl',
                       help='Path to training data')
    parser.add_argument('--output', type=str, default='models/orchestrator_finetuned',
                       help='Output directory')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    
    args = parser.parse_args()
    
    # Set model to orchestrator
    sys.argv = [
        'finetune_orchestrator.py',
        '--model', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
        '--data', args.data,
        '--output', args.output,
        '--epochs', str(args.epochs),
        '--batch_size', str(args.batch_size),
        '--learning_rate', '2e-4',
        '--lora_r', '8',
        '--lora_alpha', '16'
    ]
    
    train_main()


if __name__ == "__main__":
    main()
