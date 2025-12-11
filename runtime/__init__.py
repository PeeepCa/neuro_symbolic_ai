"""
Unified runtime layer for hybrid neuro-symbolic AI system.

Supports multiple hardware platforms:
- Apple Silicon (M1/M2/M3) via llama.cpp with Metal
- NVIDIA CUDA via vLLM with TensorRT
- Intel ARC via llama.cpp
- CPU fallback via llama.cpp

Auto-detects hardware and selects optimal runtime.
"""

from .runtime_auto import get_runtime, detect_hardware
from .unified_inference import UnifiedInference

__all__ = ['get_runtime', 'detect_hardware', 'UnifiedInference']
