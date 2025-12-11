"""
Adapter manager for LoRA adapter lifecycle management.

Manages:
- Adapter registry (OCR, Vision, Code, Math, Knowledge, Summary)
- Hot-swapping with <50ms load time
- Adapter caching and preloading
- Memory management (unload unused adapters)
- Adapter versioning and metadata
"""

import logging
from typing import Optional, Dict, Any, List
from pathlib import Path
import time
import yaml

logger = logging.getLogger(__name__)


class AdapterInfo:
    """Information about a LoRA adapter."""
    
    def __init__(
        self,
        name: str,
        path: str,
        description: str = "",
        version: str = "1.0",
        specialty: str = "",
        size_mb: float = 0.0
    ):
        self.name = name
        self.path = path
        self.description = description
        self.version = version
        self.specialty = specialty
        self.size_mb = size_mb
        self.loaded = False
        self.last_used = None
        self.load_count = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'name': self.name,
            'path': self.path,
            'description': self.description,
            'version': self.version,
            'specialty': self.specialty,
            'size_mb': self.size_mb,
            'loaded': self.loaded,
            'last_used': self.last_used,
            'load_count': self.load_count,
        }


class AdapterManager:
    """
    Manages LoRA adapter lifecycle.
    
    Features:
    - Fast loading/unloading (<50ms target)
    - Memory management
    - Adapter caching
    - Usage tracking
    """
    
    def __init__(
        self,
        runtime,
        config_path: str = "configs/adapters.yaml",
        max_loaded: int = 1,
        auto_unload: bool = True
    ):
        """
        Initialize adapter manager.
        
        Args:
            runtime: Runtime instance (UnifiedInference)
            config_path: Path to adapter configuration
            max_loaded: Maximum adapters to keep in memory
            auto_unload: Automatically unload unused adapters
        """
        self.runtime = runtime
        self.config_path = config_path
        self.max_loaded = max_loaded
        self.auto_unload = auto_unload
        
        self.adapters: Dict[str, AdapterInfo] = {}
        self.loaded_adapters: List[str] = []
        self.current_adapter: Optional[str] = None
        
        self._load_adapter_registry()
    
    def _load_adapter_registry(self):
        """Load adapter registry from config file."""
        config_file = Path(self.config_path)
        
        if not config_file.exists():
            logger.warning(f"Adapter config not found: {config_file}")
            self._create_default_registry()
            return
        
        try:
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            
            adapters_config = config.get('adapters', {})
            
            for name, info in adapters_config.items():
                adapter = AdapterInfo(
                    name=name,
                    path=info.get('path', ''),
                    description=info.get('description', ''),
                    version=info.get('version', '1.0'),
                    specialty=info.get('specialty', ''),
                    size_mb=info.get('size_mb', 0.0)
                )
                self.adapters[name] = adapter
            
            logger.info(f"Loaded {len(self.adapters)} adapters from registry")
            
        except Exception as e:
            logger.error(f"Failed to load adapter registry: {e}")
            self._create_default_registry()
    
    def _create_default_registry(self):
        """Create default adapter registry."""
        default_adapters = {
            'ocr': AdapterInfo(
                name='ocr',
                path='models/adapters/ocr/adapter.gguf',
                description='OCR specialist for text extraction from images',
                specialty='optical_character_recognition',
                size_mb=15.0
            ),
            'vision': AdapterInfo(
                name='vision',
                path='models/adapters/vision/adapter.gguf',
                description='Vision classifier for image understanding',
                specialty='image_classification',
                size_mb=20.0
            ),
            'code': AdapterInfo(
                name='code',
                path='models/adapters/code/adapter.gguf',
                description='Code generation and analysis specialist',
                specialty='code_generation',
                size_mb=25.0
            ),
            'math': AdapterInfo(
                name='math',
                path='models/adapters/math/adapter.gguf',
                description='Mathematical reasoning and problem solving',
                specialty='mathematical_reasoning',
                size_mb=18.0
            ),
            'knowledge': AdapterInfo(
                name='knowledge',
                path='models/adapters/knowledge/adapter.gguf',
                description='Knowledge retrieval and reasoning',
                specialty='knowledge_reasoning',
                size_mb=22.0
            ),
            'summary': AdapterInfo(
                name='summary',
                path='models/adapters/summary/adapter.gguf',
                description='Text summarization specialist',
                specialty='summarization',
                size_mb=16.0
            ),
        }
        
        self.adapters = default_adapters
        logger.info(f"Created default adapter registry with {len(self.adapters)} adapters")
    
    def load_adapter(
        self,
        adapter_name: str,
        force: bool = False
    ) -> bool:
        """
        Load an adapter.
        
        Args:
            adapter_name: Name of adapter to load
            force: Force reload even if already loaded
            
        Returns:
            True if successful (should be <50ms)
        """
        if adapter_name not in self.adapters:
            logger.error(f"Adapter '{adapter_name}' not found in registry")
            return False
        
        adapter = self.adapters[adapter_name]
        
        # Check if already loaded
        if not force and adapter.loaded and self.current_adapter == adapter_name:
            logger.debug(f"Adapter '{adapter_name}' already loaded")
            adapter.last_used = time.time()
            return True
        
        # Check memory limits
        if len(self.loaded_adapters) >= self.max_loaded:
            self._unload_least_used()
        
        # Load adapter
        start_time = time.time()
        
        success = self.runtime.load_adapter(adapter_name, adapter.path)
        
        load_time = (time.time() - start_time) * 1000  # ms
        
        if success:
            adapter.loaded = True
            adapter.last_used = time.time()
            adapter.load_count += 1
            
            if adapter_name not in self.loaded_adapters:
                self.loaded_adapters.append(adapter_name)
            
            self.current_adapter = adapter_name
            
            logger.info(f"Adapter '{adapter_name}' loaded in {load_time:.1f}ms")
            
            if load_time > 50:
                logger.warning(f"Load time {load_time:.1f}ms exceeds 50ms target")
            
            return True
        else:
            logger.error(f"Failed to load adapter '{adapter_name}'")
            return False
    
    def unload_adapter(self, adapter_name: str) -> bool:
        """
        Unload an adapter.
        
        Args:
            adapter_name: Name of adapter to unload
            
        Returns:
            True if successful
        """
        if adapter_name not in self.adapters:
            return False
        
        adapter = self.adapters[adapter_name]
        
        if not adapter.loaded:
            return True
        
        success = self.runtime.unload_adapter()
        
        if success:
            adapter.loaded = False
            if adapter_name in self.loaded_adapters:
                self.loaded_adapters.remove(adapter_name)
            
            if self.current_adapter == adapter_name:
                self.current_adapter = None
            
            logger.info(f"Adapter '{adapter_name}' unloaded")
            return True
        
        return False
    
    def _unload_least_used(self):
        """Unload the least recently used adapter."""
        if not self.loaded_adapters:
            return
        
        # Find least recently used
        lru_adapter = None
        lru_time = float('inf')
        
        for name in self.loaded_adapters:
            adapter = self.adapters[name]
            if adapter.last_used and adapter.last_used < lru_time:
                lru_time = adapter.last_used
                lru_adapter = name
        
        if lru_adapter:
            logger.info(f"Unloading least recently used adapter: {lru_adapter}")
            self.unload_adapter(lru_adapter)
    
    def get_adapter_info(self, adapter_name: str) -> Optional[Dict[str, Any]]:
        """
        Get information about an adapter.
        
        Args:
            adapter_name: Adapter name
            
        Returns:
            Adapter info dictionary or None
        """
        if adapter_name not in self.adapters:
            return None
        
        return self.adapters[adapter_name].to_dict()
    
    def list_adapters(self, loaded_only: bool = False) -> List[Dict[str, Any]]:
        """
        List all adapters.
        
        Args:
            loaded_only: Only list loaded adapters
            
        Returns:
            List of adapter info dictionaries
        """
        adapters = []
        
        for name, adapter in self.adapters.items():
            if loaded_only and not adapter.loaded:
                continue
            adapters.append(adapter.to_dict())
        
        return adapters
    
    def get_current_adapter(self) -> Optional[str]:
        """
        Get currently loaded adapter name.
        
        Returns:
            Adapter name or None
        """
        return self.current_adapter
    
    def preload_adapters(self, adapter_names: List[str]):
        """
        Preload multiple adapters (if memory allows).
        
        Args:
            adapter_names: List of adapter names to preload
        """
        for name in adapter_names:
            if len(self.loaded_adapters) >= self.max_loaded:
                break
            self.load_adapter(name)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get adapter usage statistics.
        
        Returns:
            Statistics dictionary
        """
        total_adapters = len(self.adapters)
        loaded_adapters = len(self.loaded_adapters)
        
        most_used = None
        max_count = 0
        
        for name, adapter in self.adapters.items():
            if adapter.load_count > max_count:
                max_count = adapter.load_count
                most_used = name
        
        return {
            'total_adapters': total_adapters,
            'loaded_adapters': loaded_adapters,
            'current_adapter': self.current_adapter,
            'most_used_adapter': most_used,
            'max_loaded': self.max_loaded,
            'auto_unload': self.auto_unload,
        }
