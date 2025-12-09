"""Memory monitoring utilities for tracking system and model memory usage."""

import psutil
import torch
from typing import Dict, Optional
from utils.logging import get_logger

logger = get_logger(__name__)


class MemoryMonitor:
    """Monitor system and GPU/MPS memory usage."""
    
    def __init__(self, threshold_mb: int = 6144):
        """
        Initialize memory monitor.
        
        Args:
            threshold_mb: Memory threshold in MB to trigger warnings
        """
        self.threshold_mb = threshold_mb
        self.threshold_bytes = threshold_mb * 1024 * 1024
        
    def get_system_memory(self) -> Dict[str, float]:
        """
        Get system memory statistics.
        
        Returns:
            Dictionary with memory stats in MB
        """
        memory = psutil.virtual_memory()
        
        return {
            'total_mb': memory.total / (1024 * 1024),
            'available_mb': memory.available / (1024 * 1024),
            'used_mb': memory.used / (1024 * 1024),
            'percent': memory.percent
        }
    
    def get_process_memory(self) -> Dict[str, float]:
        """
        Get current process memory usage.
        
        Returns:
            Dictionary with process memory stats in MB
        """
        process = psutil.Process()
        memory_info = process.memory_info()
        
        return {
            'rss_mb': memory_info.rss / (1024 * 1024),  # Resident Set Size
            'vms_mb': memory_info.vms / (1024 * 1024),  # Virtual Memory Size
        }
    
    def get_gpu_memory(self, device: str) -> Optional[Dict[str, float]]:
        """
        Get GPU/MPS memory usage if available.
        
        Args:
            device: Device type ('cuda', 'mps', or 'cpu')
            
        Returns:
            Dictionary with GPU memory stats in MB, or None if not applicable
        """
        if device == 'cuda' and torch.cuda.is_available():
            return {
                'allocated_mb': torch.cuda.memory_allocated() / (1024 * 1024),
                'reserved_mb': torch.cuda.memory_reserved() / (1024 * 1024),
                'max_allocated_mb': torch.cuda.max_memory_allocated() / (1024 * 1024)
            }
        elif device == 'mps' and torch.backends.mps.is_available():
            return {
                'allocated_mb': torch.mps.current_allocated_memory() / (1024 * 1024),
                'driver_allocated_mb': torch.mps.driver_allocated_memory() / (1024 * 1024)
            }
        
        return None
    
    def get_all_stats(self, device: str = 'cpu') -> Dict:
        """
        Get comprehensive memory statistics.
        
        Args:
            device: Device type for GPU stats
            
        Returns:
            Dictionary with all memory statistics
        """
        stats = {
            'system': self.get_system_memory(),
            'process': self.get_process_memory()
        }
        
        gpu_stats = self.get_gpu_memory(device)
        if gpu_stats:
            stats['gpu'] = gpu_stats
        
        return stats
    
    def log_memory_stats(self, device: str = 'cpu', prefix: str = ""):
        """
        Log current memory statistics.
        
        Args:
            device: Device type for GPU stats
            prefix: Optional prefix for log message
        """
        stats = self.get_all_stats(device)
        
        system = stats['system']
        process = stats['process']
        
        msg = f"{prefix}Memory - System: {system['used_mb']:.1f}/{system['total_mb']:.1f}MB ({system['percent']:.1f}%), "
        msg += f"Process: {process['rss_mb']:.1f}MB"
        
        if 'gpu' in stats:
            gpu = stats['gpu']
            if 'allocated_mb' in gpu:
                msg += f", GPU: {gpu['allocated_mb']:.1f}MB"
        
        logger.info(msg)
    
    def check_memory_threshold(self, device: str = 'cpu') -> bool:
        """
        Check if memory usage exceeds threshold.
        
        Args:
            device: Device type
            
        Returns:
            True if threshold exceeded, False otherwise
        """
        stats = self.get_all_stats(device)
        process_mb = stats['process']['rss_mb']
        
        if process_mb > self.threshold_mb:
            logger.warning(
                f"Memory threshold exceeded: {process_mb:.1f}MB > {self.threshold_mb}MB"
            )
            return True
        
        return False
    
    def get_available_memory_mb(self) -> float:
        """
        Get available system memory in MB.
        
        Returns:
            Available memory in MB
        """
        return self.get_system_memory()['available_mb']
    
    def estimate_model_memory(self, num_parameters: int, bits: int = 32) -> float:
        """
        Estimate memory required for a model.
        
        Args:
            num_parameters: Number of model parameters
            bits: Bits per parameter (32 for fp32, 16 for fp16, 8 for int8)
            
        Returns:
            Estimated memory in MB
        """
        bytes_per_param = bits / 8
        total_bytes = num_parameters * bytes_per_param
        
        # Add 20% overhead for activations and gradients
        total_bytes *= 1.2
        
        return total_bytes / (1024 * 1024)
    
    def can_load_model(self, num_parameters: int, bits: int = 32, safety_margin_mb: int = 1024) -> bool:
        """
        Check if there's enough memory to load a model.
        
        Args:
            num_parameters: Number of model parameters
            bits: Bits per parameter
            safety_margin_mb: Safety margin in MB
            
        Returns:
            True if model can be loaded, False otherwise
        """
        estimated_mb = self.estimate_model_memory(num_parameters, bits)
        available_mb = self.get_available_memory_mb()
        
        required_mb = estimated_mb + safety_margin_mb
        
        if available_mb < required_mb:
            logger.warning(
                f"Insufficient memory to load model: need {required_mb:.1f}MB, "
                f"available {available_mb:.1f}MB"
            )
            return False
        
        return True


# Global memory monitor instance
_global_monitor: Optional[MemoryMonitor] = None


def get_memory_monitor(threshold_mb: int = 6144) -> MemoryMonitor:
    """
    Get or create global memory monitor instance.
    
    Args:
        threshold_mb: Memory threshold in MB
        
    Returns:
        MemoryMonitor instance
    """
    global _global_monitor
    
    if _global_monitor is None:
        _global_monitor = MemoryMonitor(threshold_mb)
    
    return _global_monitor


def log_memory(device: str = 'cpu', prefix: str = ""):
    """
    Convenience function to log memory stats.
    
    Args:
        device: Device type
        prefix: Optional prefix for log message
    """
    monitor = get_memory_monitor()
    monitor.log_memory_stats(device, prefix)


def check_memory(device: str = 'cpu') -> bool:
    """
    Convenience function to check memory threshold.
    
    Args:
        device: Device type
        
    Returns:
        True if threshold exceeded
    """
    monitor = get_memory_monitor()
    return monitor.check_memory_threshold(device)
