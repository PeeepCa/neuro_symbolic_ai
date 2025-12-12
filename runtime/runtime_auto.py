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
        self.has_intel_gpu = self._detect_intel_gpu()  # Broader Intel GPU detection
        self.has_npu = self._detect_npu()  # Intel NPU detection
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
        """Detect Intel ARC discrete GPU."""
        gpu_names = self._get_windows_gpu_names()
        if gpu_names:
            return "Intel(R) Arc" in gpu_names
        
        # Fallback for Linux
        if self.platform == "Linux":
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
    
    def _detect_intel_gpu(self) -> bool:
        """Detect any Intel GPU (integrated or discrete) including Core Ultra."""
        gpu_names = self._get_windows_gpu_names()
        if gpu_names:
            # Detect various Intel GPU types
            intel_patterns = [
                "Intel(R) Arc",
                "Intel(R) Iris",
                "Intel(R) UHD",
                "Intel(R) Graphics",
                "Intel(R) Core(TM) Ultra",  # Core Ultra integrated
            ]
            return any(pattern in gpu_names for pattern in intel_patterns)
        
        # Fallback for Linux
        if self.platform == "Linux":
            try:
                result = subprocess.run(
                    ["lspci"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                return "Intel" in result.stdout and ("VGA" in result.stdout or "Display" in result.stdout)
            except Exception:
                return False
        return False
    
    def _get_windows_gpu_names(self) -> str:
        """Get GPU names on Windows using PowerShell (works on Win10/11)."""
        if self.platform != "Windows":
            return ""
        
        try:
            # Use PowerShell Get-CimInstance (works on Windows 10/11)
            result = subprocess.run(
                ["powershell", "-Command", 
                 "Get-CimInstance -ClassName Win32_VideoController | Select-Object -ExpandProperty Name"],
                capture_output=True,
                text=True,
                timeout=10
            )
            return result.stdout
        except Exception:
            # Fallback to wmic for older Windows
            try:
                result = subprocess.run(
                    ["wmic", "path", "win32_VideoController", "get", "name"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                return result.stdout
            except Exception:
                return ""
    
    def _detect_npu(self) -> bool:
        """Detect Intel NPU (Neural Processing Unit) for Core Ultra."""
        if self.platform == "Windows":
            try:
                # Check for Intel AI Boost / NPU in device manager
                result = subprocess.run(
                    ["wmic", "path", "win32_PnPEntity", "where", 
                     "caption like '%Intel%AI%' or caption like '%NPU%'", "get", "caption"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    shell=True
                )
                return "Intel" in result.stdout and ("AI" in result.stdout or "NPU" in result.stdout)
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
            Runtime name: 'vllm', 'llamacpp_metal', 'llamacpp_arc', 'llamacpp_intel', 'llamacpp_cpu'
        """
        if self.has_cuda:
            # vLLM doesn't work on Windows, use HuggingFace instead
            if self.platform == "Windows":
                logger.info("Detected NVIDIA CUDA GPU on Windows - using HuggingFace runtime")
                return "huggingface_cuda"
            else:
                logger.info("Detected NVIDIA CUDA GPU - using vLLM runtime")
                return "vllm"
        elif self.has_mps:
            logger.info("Detected Apple Silicon with Metal - using llama.cpp Metal runtime")
            return "llamacpp_metal"
        elif self.has_arc:
            logger.info("Detected Intel ARC discrete GPU - using llama.cpp ARC runtime")
            return "llamacpp_arc"
        elif self.has_intel_gpu:
            logger.info("Detected Intel integrated GPU - using llama.cpp Intel runtime")
            return "llamacpp_intel"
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
            f"intel_gpu={self.has_intel_gpu}, npu={self.has_npu}, "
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
    
    elif runtime_type == "huggingface_cuda":
        from .runtime_huggingface import HuggingFaceRuntime
        config['device'] = 'cuda'
        config['quantization'] = '4bit'
        logger.info("Initializing HuggingFace runtime for CUDA (Windows)")
        return HuggingFaceRuntime(config)
    
    elif runtime_type in ["llamacpp_metal", "llamacpp_arc", "llamacpp_intel", "llamacpp_cpu"]:
        from .runtime_llamacpp import LlamaCppRuntime
        
        # Set device-specific config
        if runtime_type == "llamacpp_metal":
            # Merge Apple Silicon specific config
            if 'apple_silicon' in config:
                logger.info("Applying Apple Silicon configuration")
                config.update(config['apple_silicon'])
                
            config['use_metal'] = True
            config['use_gpu'] = True
            logger.info("Initializing llama.cpp runtime with Metal acceleration")
        elif runtime_type == "llamacpp_arc":
            config['use_gpu'] = False  # ARC discrete GPU - SYCL support coming soon
            config['use_intel'] = True
            logger.info("Initializing llama.cpp runtime for Intel ARC discrete GPU")
        elif runtime_type == "llamacpp_intel":
            config['use_gpu'] = False  # Intel integrated GPU
            config['use_intel'] = True
            logger.info("Initializing llama.cpp runtime for Intel integrated GPU")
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
