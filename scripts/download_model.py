"""
Helper script to download base models from HuggingFace.

Usage:
    python scripts/download_model.py --model tinyllama  # For 8GB systems
    python scripts/download_model.py --model qwen       # For 16GB+ systems
"""

import argparse
import urllib.request
import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


MODELS = {
    'tinyllama': {
        'name': 'TinyLlama 1.1B (Recommended for 8GB)',
        'url': 'https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf',
        'path': 'models/base/tinyllama-1.1b/model.gguf',
        'size': '669 MB'
    },
    'qwen': {
        'name': 'Qwen2.5 7B (Recommended for 16GB+)',
        'url': 'https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf',
        'path': 'models/base/qwen2.5-7b/model.gguf',
        'size': '4.4 GB'
    },
    'glm': {
        'name': 'GLM-4.6V-Flash (Vision + Reasoning, 16GB+)',
        'url': 'https://huggingface.co/Edge-Quant/GLM-4.6V-Flash-Q4_K_M-GGUF/resolve/main/glm-4.6v-flash-q4_k_m.gguf',
        'path': 'models/base/glm-4.6v-flash/model.gguf',
        'size': '~3.5 GB'
    }
}


def download_with_progress(url: str, output_path: Path):
    """Download file with progress bar."""
    
    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        downloaded = count * block_size / (1024 * 1024)
        total = total_size / (1024 * 1024)
        sys.stdout.write(f'\r  Progress: {percent}% ({downloaded:.1f}/{total:.1f} MB)')
        sys.stdout.flush()
    
    try:
        logger.info(f"Downloading to: {output_path}")
        logger.info("This may take a few minutes...")
        
        urllib.request.urlretrieve(url, output_path, progress_hook)
        
        print()  # New line after progress
        logger.info("✓ Download complete!")
        return True
        
    except Exception as e:
        logger.error(f"\n✗ Download failed: {e}")
        logger.info("\nManual download instructions:")
        logger.info(f"1. Visit: {url}")
        logger.info(f"2. Download the file")
        logger.info(f"3. Place it at: {output_path}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download base model")
    parser.add_argument('--model', choices=['tinyllama', 'qwen', 'glm'], default='tinyllama',
                       help='Model to download (default: tinyllama)')
    parser.add_argument('--list', action='store_true', help='List available models')
    
    args = parser.parse_args()
    
    if args.list:
        logger.info("\nAvailable models:")
        for key, info in MODELS.items():
            logger.info(f"\n  {key}:")
            logger.info(f"    Name: {info['name']}")
            logger.info(f"    Size: {info['size']}")
            logger.info(f"    Path: {info['path']}")
        return 0
    
    model_info = MODELS[args.model]
    
    logger.info(f"\n{'='*60}")
    logger.info(f"  Downloading: {model_info['name']}")
    logger.info(f"  Size: {model_info['size']}")
    logger.info(f"{'='*60}\n")
    
    # Create directory
    output_path = Path(model_info['path'])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Check if already exists
    if output_path.exists():
        logger.warning(f"Model already exists at: {output_path}")
        response = input("Overwrite? (y/n): ")
        if response.lower() != 'y':
            logger.info("Cancelled")
            return 0
    
    # Download
    success = download_with_progress(model_info['url'], output_path)
    
    if success:
        logger.info(f"\n✓ Model ready at: {output_path}")
        logger.info("\nNext steps:")
        logger.info("1. Test CLI: python cli/console.py")
        logger.info("2. Test API: python api/main.py")
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
