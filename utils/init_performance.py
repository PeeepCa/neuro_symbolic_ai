"""Performance initialization utilities for PyTorch on Apple Silicon."""

import os
import torch
from utils.logging import get_logger

logger = get_logger(__name__)


def init_performance_settings(num_threads: int = None, enable_mps_fallback: bool = True) -> None:
    """
    Initialize PyTorch performance settings for optimal GPU/CPU utilization.
    
    This function should be called at the very start of the application,
    before loading any models.
    
    Args:
        num_threads: Number of threads for PyTorch operations. 
                    If None, auto-detects based on CPU cores.
        enable_mps_fallback: Enable MPS fallback for unsupported operations
    """
    # Auto-detect number of CPU cores if not specified or invalid
    if num_threads is None or num_threads <= 0:
        try:
            import multiprocessing
            num_threads = multiprocessing.cpu_count()
            # If 0 was passed (auto specific), maybe try to be smarter or just use all cores
            # The comment in yaml said 75%, let's stick to full count for simplicity for now
            # or respect the intention if it was meant to be partial.
            # For now, safe default is all cores.
        except:
            num_threads = 8  # Default fallback
    
    # Set PyTorch threading
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(num_threads)
    
    # Set environment variables for OpenMP and MKL
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    os.environ['MKL_NUM_THREADS'] = str(num_threads)
    
    # Enable MPS fallback if requested and available
    if enable_mps_fallback and torch.backends.mps.is_available():
        try:
            torch.backends.mps.enable_fallback(True)
            logger.info("MPS fallback enabled for unsupported operations")
        except AttributeError:
            # Older PyTorch versions may not have this
            logger.debug("MPS fallback not available in this PyTorch version")
    
    logger.info(f"Performance settings initialized:")
    logger.info(f"  - PyTorch threads: {torch.get_num_threads()}")
    logger.info(f"  - Interop threads: {torch.get_num_interop_threads()}")
    logger.info(f"  - OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS')}")
    logger.info(f"  - MKL_NUM_THREADS: {os.environ.get('MKL_NUM_THREADS')}")
    logger.info(f"  - MPS available: {torch.backends.mps.is_available()}")
    logger.info(f"  - CUDA available: {torch.cuda.is_available()}")


def optimize_model_for_inference(model: torch.nn.Module, device: str) -> torch.nn.Module:
    """
    Optimize a model for inference.
    
    Args:
        model: PyTorch model to optimize
        device: Device the model is on ('cpu', 'mps', 'cuda')
    
    Returns:
        Optimized model
    """
    # Set to eval mode
    model.eval()
    
    # Disable gradient computation
    for param in model.parameters():
        param.requires_grad = False
    
    # Try to use torch.compile if available (PyTorch 2.0+)
    # Note: This may not work well with all models, especially on MPS
    # Disabled by default for stability
    try:
        if hasattr(torch, 'compile') and device == 'cuda':
            # Only enable on CUDA for now, MPS support is experimental
            logger.info("Attempting to compile model with torch.compile()")
            model = torch.compile(model, mode='reduce-overhead')
            logger.info("Model compiled successfully")
    except Exception as e:
        logger.debug(f"Could not compile model: {e}")
    
    return model


def clear_gpu_cache(device: str) -> None:
    """
    Clear GPU cache to free up memory.
    
    Args:
        device: Device type ('cuda', 'mps', 'cpu')
    """
    if device == 'cuda' and torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.debug("CUDA cache cleared")
    elif device == 'mps' and torch.backends.mps.is_available():
        torch.mps.empty_cache()
        logger.debug("MPS cache cleared")


def get_optimal_batch_size(device: str, model_size_mb: float = 1000) -> int:
    """
    Estimate optimal batch size based on available memory.
    
    Args:
        device: Device type
        model_size_mb: Estimated model size in MB
    
    Returns:
        Recommended batch size
    """
    if device == 'cpu':
        return 1  # Conservative for CPU
    
    # For MPS, be conservative with batch size
    # M2 has shared memory architecture
    if device == 'mps':
        # Estimate based on model size
        if model_size_mb < 500:
            return 4
        elif model_size_mb < 2000:
            return 2
        else:
            return 1
    
    # For CUDA, can be more aggressive
    if device == 'cuda':
        try:
            total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
            if total_memory > 16000:
                return 8
            elif total_memory > 8000:
                return 4
            else:
                return 2
        except:
            return 2
    
    return 1
