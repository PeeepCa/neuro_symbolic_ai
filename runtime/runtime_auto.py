"""
Auto-detection and initialization of appropriate runtime based on hardware.

Detects:
- Apple Silicon (M1/M2/M3) → llama.cpp with Metal
- NVIDIA CUDA → vLLM with TensorRT
- Intel ARC → llama.cpp with CPU/ARC
- No GPU → llama.cpp CPU fallback
"""

import platform
import subprocess
import logging
from typing import Optional, Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class HardwareInfo:
    """Hardware detection information."""
    
    def __init__(self):
        self.platform = platform.system()
        self.machine = platform.machine()
        self.has_cuda = self._detect_cuda()
        self.has_mps = self._detect_mps()
        self.has_arc = self._detect_arc()
        self.cpu_count = self._get_cpu_count()
        self.memory_gb = self._get_memory_gb()
        
    def _detect_cuda(self) -> bool:
        """Detect NVIDIA CUDA availability."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def _detect_mps(self) -> bool:
        """Detect Apple Metal Performance Shaders."""
        try:
            import torch
            return torch.backends.mps.is_available()
        except (ImportError, AttributeError):
            return False
    
    def _detect_arc(self) -> bool:
        """Detect Intel ARC GPU."""
        # Check for Intel GPU on system
        if self.platform == "Windows":
            try:
                result = subprocess.run(
                    ["wmic", "path", "win32_VideoController", "get", "name"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                return "Intel(R) Arc" in result.stdout
            except Exception:
                return False
        elif self.platform == "Linux":
            try:
                result = subprocess.run(
                    ["lspci"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                return "Intel" in result.stdout and "Arc" in result.stdout
            except Exception:
                return False
        return False
    
    def _get_cpu_count(self) -> int:
        """Get number of CPU cores."""
        import os
        return os.cpu_count() or 4
    
    def _get_memory_gb(self) -> float:
        """Get total system memory in GB."""
        try:
            import psutil
            return psutil.virtual_memory().total / (1024**3)
        except ImportError:
            # Fallback estimate
            return 8.0
    
    def get_optimal_runtime(self) -> str:
        """
        Determine optimal runtime based on hardware.
        
        Returns:
            Runtime name: 'vllm', 'llamacpp_metal', 'llamacpp_arc', 'llamacpp_cpu'
        """
        if self.has_cuda:
            logger.info("Detected NVIDIA CUDA GPU - using vLLM runtime")
            return "vllm"
        elif self.has_mps:
            logger.info("Detected Apple Silicon with Metal - using llama.cpp Metal runtime")
            return "llamacpp_metal"
        elif self.has_arc:
            logger.info("Detected Intel ARC GPU - using llama.cpp ARC runtime")
            return "llamacpp_arc"
        else:
            logger.info("No GPU detected - using llama.cpp CPU runtime")
            return "llamacpp_cpu"
    
    def get_optimal_quantization(self) -> str:
        """
        Get optimal quantization level based on hardware.
        
        Returns:
            Quantization format: 'q4_k_m', 'q3_k_s', etc.
        """
        if self.has_cuda:
            # CUDA can handle higher precision
            return "q4_k_m"
        elif self.has_mps:
            # Apple Silicon optimized
            if self.memory_gb >= 16:
                return "q4_k_m"
            else:
                return "q4_k_s"  # More aggressive for 8GB
        elif self.has_arc:
            return "q4_k_m"
        else:
            # CPU needs aggressive quantization
            if self.memory_gb >= 16:
                return "q4_k_m"
            else:
                return "q3_k_s"
    
    def get_optimal_threads(self) -> int:
        """Get optimal thread count for CPU inference."""
        # Use 75% of available cores
        return max(1, int(self.cpu_count * 0.75))
    
    def __repr__(self) -> str:
        return (
            f"HardwareInfo(platform={self.platform}, "
            f"cuda={self.has_cuda}, mps={self.has_mps}, arc={self.has_arc}, "
            f"cpu_count={self.cpu_count}, memory_gb={self.memory_gb:.1f})"
        )


def detect_hardware() -> HardwareInfo:
    """
    Detect system hardware capabilities.
    
    Returns:
        HardwareInfo object with detection results
    """
    hw_info = HardwareInfo()
    logger.info(f"Hardware detected: {hw_info}")
    return hw_info


def get_runtime(config: Optional[Dict[str, Any]] = None):
    """
    Get appropriate runtime instance based on hardware detection.
    
    Args:
        config: Optional runtime configuration
        
    Returns:
        Runtime instance (LlamaCppRuntime or VLLMRuntime)
    """
    hw_info = detect_hardware()
    runtime_type = hw_info.get_optimal_runtime()
    
    # Default config
    if config is None:
        config = {
            'quantization': hw_info.get_optimal_quantization(),
            'threads': hw_info.get_optimal_threads(),
            'memory_gb': hw_info.memory_gb,
        }
    
    # Import and instantiate appropriate runtime
    if runtime_type == "vllm":
        from .runtime_vllm import VLLMRuntime
        logger.info("Initializing vLLM runtime for CUDA")
        return VLLMRuntime(config)
    
    elif runtime_type in ["llamacpp_metal", "llamacpp_arc", "llamacpp_cpu"]:
        from .runtime_llamacpp import LlamaCppRuntime
        
        # Set device-specific config
        if runtime_type == "llamacpp_metal":
            config['use_metal'] = True
            config['use_gpu'] = True
            logger.info("Initializing llama.cpp runtime with Metal acceleration")
        elif runtime_type == "llamacpp_arc":
            config['use_gpu'] = False  # ARC support via CPU path for now
            logger.info("Initializing llama.cpp runtime for Intel ARC")
        else:
            config['use_gpu'] = False
            logger.info("Initializing llama.cpp runtime for CPU")
        
        return LlamaCppRuntime(config)
    
    else:
        raise RuntimeError(f"Unknown runtime type: {runtime_type}")


def get_runtime_info() -> Dict[str, Any]:
    """
    Get information about current runtime and hardware.
    
    Returns:
        Dictionary with runtime information
    """
    hw_info = detect_hardware()
    runtime_type = hw_info.get_optimal_runtime()
    
    return {
        'platform': hw_info.platform,
        'machine': hw_info.machine,
        'runtime': runtime_type,
        'hardware': {
            'cuda': hw_info.has_cuda,
            'mps': hw_info.has_mps,
            'arc': hw_info.has_arc,
            'cpu_count': hw_info.cpu_count,
            'memory_gb': round(hw_info.memory_gb, 1),
        },
        'optimal_settings': {
            'quantization': hw_info.get_optimal_quantization(),
            'threads': hw_info.get_optimal_threads(),
        }
    }
