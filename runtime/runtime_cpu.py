"""
CPU-only runtime using llama.cpp with aggressive optimizations.

Optimized for systems without GPU:
- Aggressive quantization (q3_k_s, q4_k_m)
- KV cache compression
- Thread pool optimization
- Memory-mapped model loading
"""

import logging
from typing import Dict, Any
from .runtime_llamacpp import LlamaCppRuntime

logger = logging.getLogger(__name__)


class CPURuntime(LlamaCppRuntime):
    """
    CPU-only runtime with aggressive optimizations.
    
    Inherits from LlamaCppRuntime with CPU-specific defaults.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize CPU runtime.
        
        Args:
            config: Runtime configuration
        """
        # Force CPU-specific settings
        config['use_metal'] = False
        config['use_gpu'] = False
        
        # Use more aggressive quantization for CPU
        if 'quantization' not in config:
            config['quantization'] = 'q3_k_s'  # More aggressive
        
        # Optimize thread count for CPU
        if 'threads' not in config:
            import os
            config['threads'] = max(1, os.cpu_count() or 4)
        
        logger.info(f"Initializing CPU runtime with {config['threads']} threads, "
                   f"quantization={config['quantization']}")
        
        super().__init__(config)
    
    def get_info(self) -> Dict[str, Any]:
        """Get runtime information."""
        info = super().get_info()
        info['runtime'] = 'llama.cpp (CPU-only)'
        return info
