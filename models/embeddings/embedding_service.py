"""Embedding service using BGE-small-en model."""

import torch
from sentence_transformers import SentenceTransformer
from typing import List, Union, Dict
import yaml
import numpy as np
from utils.logging import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Service for generating text embeddings using BGE-small-en."""
    
    def __init__(self, config_path: Union[str, Dict] = "configs/runtime.yaml"):
        """
        Initialize the embedding service.
        
        Args:
            config_path: Path to configuration file OR configuration dictionary
        """
        if isinstance(config_path, dict):
            self.config = config_path
        else:
            self.config = self._load_config(config_path)
            
        self.model_config = self.config['models']['embeddings']
        self.device = self._get_device()
        self.model = None
        
        logger.info("EmbeddingService initialized")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_device(self) -> str:
        """Determine the appropriate device for model execution.
        
        Supports 'auto' mode which automatically detects the best available device.
        Priority: CUDA → MPS (Apple Silicon) → CPU
        """
        device_config = self.model_config.get('device', 'cpu')
        
        # Auto-detect best available device
        if device_config == 'auto':
            if torch.cuda.is_available():
                logger.info("Auto-detected CUDA GPU, using cuda")
                return 'cuda'
            elif torch.backends.mps.is_available():
                logger.info("Auto-detected Apple Silicon, using MPS")
                return 'mps'
            else:
                logger.info("No GPU detected, using CPU")
                return 'cpu'
        
        # Explicit device selection with fallback
        if device_config == 'mps' and torch.backends.mps.is_available():
            return 'mps'
        elif device_config == 'cuda' and torch.cuda.is_available():
            return 'cuda'
        elif device_config == 'cpu':
            return 'cpu'
        else:
            logger.warning(f"Requested device '{device_config}' not available, falling back to CPU")
            return 'cpu'
    
    def load_model(self) -> None:
        """Load the BGE-small-en embedding model."""
        if self.model is not None:
            logger.info("Model already loaded")
            return
        
        try:
            model_name = self.model_config['name']
            logger.info(f"Loading embedding model: {model_name}")
            
            self.model = SentenceTransformer(model_name, device=self.device)
            
            logger.info(f"Model loaded successfully on {self.device}")
            logger.info(f"Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
        
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def embed(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        batch_size: int = 32,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text string or list of text strings
            normalize: Whether to normalize embeddings to unit length
            batch_size: Batch size for processing multiple texts
            show_progress: Whether to show progress bar
        
        Returns:
            Numpy array of embeddings (shape: [num_texts, embedding_dim])
        """
        if self.model is None:
            self.load_model()
        
        # Convert single text to list
        single_text = isinstance(texts, str)
        if single_text:
            texts = [texts]
        
        try:
            # Generate embeddings
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=normalize,
                convert_to_numpy=True
            )
            
            logger.info(f"Generated embeddings for {len(texts)} text(s)")
            
            # Return single embedding if input was single text
            if single_text:
                return embeddings[0]
            
            return embeddings
        
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def embed_query(
        self,
        query: str,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Generate embedding for a search query.
        
        Args:
            query: Search query text
            normalize: Whether to normalize embedding
        
        Returns:
            Query embedding as numpy array
        """
        # For BGE models, queries should be prefixed with "Represent this sentence for searching relevant passages:"
        # But for simplicity, we'll use the same encoding
        return self.embed(query, normalize=normalize)
    
    def embed_documents(
        self,
        documents: List[str],
        normalize: bool = True,
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for multiple documents.
        
        Args:
            documents: List of document texts
            normalize: Whether to normalize embeddings
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
        
        Returns:
            Document embeddings as numpy array
        """
        return self.embed(
            documents,
            normalize=normalize,
            batch_size=batch_size,
            show_progress=show_progress
        )
    
    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
        
        Returns:
            Cosine similarity score
        """
        # Normalize if not already normalized
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 > 0:
            embedding1 = embedding1 / norm1
        if norm2 > 0:
            embedding2 = embedding2 / norm2
        
        similarity = np.dot(embedding1, embedding2)
        return float(similarity)
    
    def compute_similarity_matrix(
        self,
        embeddings1: np.ndarray,
        embeddings2: np.ndarray
    ) -> np.ndarray:
        """
        Compute pairwise cosine similarity matrix between two sets of embeddings.
        
        Args:
            embeddings1: First set of embeddings (shape: [n, dim])
            embeddings2: Second set of embeddings (shape: [m, dim])
        
        Returns:
            Similarity matrix (shape: [n, m])
        """
        # Normalize embeddings
        embeddings1_norm = embeddings1 / np.linalg.norm(embeddings1, axis=1, keepdims=True)
        embeddings2_norm = embeddings2 / np.linalg.norm(embeddings2, axis=1, keepdims=True)
        
        # Compute dot product
        similarity_matrix = np.dot(embeddings1_norm, embeddings2_norm.T)
        
        return similarity_matrix
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this model.
        
        Returns:
            Embedding dimension
        """
        if self.model is None:
            self.load_model()
        
        return self.model.get_sentence_embedding_dimension()
    
    def unload_model(self) -> None:
        """Unload the model from memory."""
        if self.model is not None:
            del self.model
            self.model = None
            
            if self.device == 'cuda':
                torch.cuda.empty_cache()
            elif self.device == 'mps':
                torch.mps.empty_cache()
            
            logger.info("Model unloaded from memory")


# Convenience function
def embed_text(text: Union[str, List[str]], config_path: str = "config.yaml") -> np.ndarray:
    """Quick text embedding function."""
    service = EmbeddingService(config_path)
    return service.embed(text)
