"""
Quick setup script for hybrid neuro-symbolic AI system.

Helps with:
- Installing dependencies
- Downloading base model
- Creating directory structure
- Initial configuration
"""

import subprocess
import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def run_command(cmd, description):
    """Run command and handle errors."""
    logger.info(f"\n{'='*60}")
    logger.info(f"  {description}")
    logger.info(f"{'='*60}")
    
    try:
        # Use list format to properly handle paths with spaces
        if isinstance(cmd, str):
            # Convert string command to list
            import shlex
            cmd_list = shlex.split(cmd) if not sys.platform.startswith('win') else cmd.split()
        else:
            cmd_list = cmd
        
        result = subprocess.run(cmd_list, check=True, capture_output=True, text=True)
        if result.stdout:
            logger.info(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Error: {e}")
        if e.stderr:
            logger.error(e.stderr)
        return False
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return False


def create_directories():
    """Create necessary directory structure."""
    logger.info("\n📁 Creating directory structure...")
    
    directories = [
        'models/base',
        'models/adapters/ocr',
        'models/adapters/vision',
        'models/adapters/code',
        'models/adapters/math',
        'models/adapters/knowledge',
        'models/adapters/summary',
        'models/tokenizers',
        'configs',
        'training/datasets',
        'training/notebooks',
        'logs',
        'scripts',
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        logger.info(f"  ✓ {dir_path}")
    
    logger.info("✓ Directory structure created")
    return True


def install_dependencies():
    """Install Python dependencies."""
    logger.info("\n📦 Installing dependencies...")
    
    # Check if we're in a virtual environment
    in_venv = hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    
    if not in_venv:
        logger.warning("⚠️  Not in a virtual environment!")
        logger.info("It's recommended to use a virtual environment.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return False
    
    # Install requirements
    success = run_command(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        "Installing Python packages"
    )
    
    if success:
        logger.info("✓ Dependencies installed")
    
    return success


def check_base_model():
    """Check if base model exists."""
    logger.info("\n🤖 Checking for base model...")
    
    model_paths = [
        'models/base/qwen2.5-7b/model.gguf',
        'models/base/tinyllama-1.1b/model.gguf',
        'models/base/glm-4.6v-flash/model.gguf',
    ]
    
    for model_path in model_paths:
        if Path(model_path).exists():
            logger.info(f"  ✓ Found: {model_path}")
            return True
    
    logger.warning("  ⚠️  No base model found")
    logger.info("\nTo download a base model:")
    logger.info("1. Visit: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF")
    logger.info("2. Download the q4_k_m variant")
    logger.info("3. Place in: models/base/qwen2.5-7b/model.gguf")
    logger.info("\nOr for low-memory systems (8GB):")
    logger.info("1. Visit: https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")
    logger.info("2. Download tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
    logger.info("3. Place in: models/base/tinyllama-1.1b/model.gguf")
    
    return False


def create_default_configs():
    """Create default configuration files if they don't exist."""
    logger.info("\n⚙️  Checking configuration files...")
    
    config_files = [
        'configs/system.yaml',
        'configs/runtime.yaml',
        'configs/adapters.yaml',
    ]
    
    all_exist = all(Path(f).exists() for f in config_files)
    
    if all_exist:
        logger.info("  ✓ All config files exist")
        return True
    
    logger.info("  ℹ️  Some config files missing")
    logger.info("  Configuration files should have been created during installation")
    logger.info("  If missing, check the configs/ directory")
    
    return False


def main():
    """Main setup function."""
    logger.info("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   Hybrid Neuro-Symbolic AI System - Setup                   ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    steps = [
        ("Creating directories", create_directories),
        ("Installing dependencies", install_dependencies),
        ("Creating configurations", create_default_configs),
        ("Checking base model", check_base_model),
    ]
    
    results = []
    for description, func in steps:
        try:
            success = func()
            results.append((description, success))
        except Exception as e:
            logger.error(f"Error in {description}: {e}")
            results.append((description, False))
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("  SETUP SUMMARY")
    logger.info("="*60)
    
    for description, success in results:
        status = "✓" if success else "✗"
        logger.info(f"  {status} {description}")
    
    all_success = all(success for _, success in results)
    
    if all_success:
        logger.info("\n✓ Setup complete!")
        logger.info("\nNext steps:")
        logger.info("1. Download base model (see instructions above)")
        logger.info("2. Test CLI: python cli/console.py")
        logger.info("3. Test API: python api/main.py")
        logger.info("4. Read MIGRATION.md for more details")
    else:
        logger.warning("\n⚠️  Setup completed with warnings")
        logger.info("Please address the issues above before proceeding")
    
    return 0 if all_success else 1


if __name__ == "__main__":
    sys.exit(main())
