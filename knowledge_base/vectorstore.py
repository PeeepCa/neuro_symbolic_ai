"""FAISS vector store for efficient similarity search."""

import faiss
import numpy as np
import pickle
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Union
import yaml
from utils.logging import get_logger

logger = get_logger(__name__)


class VectorStore:
    """FAISS-based vector store for document embeddings."""
    
    def __init__(self, config_path: Union[str, Dict] = "config.yaml"):
        """
        Initialize the vector store.
        
        Args:
            config_path: Path to configuration file OR configuration dictionary
        """
        if isinstance(config_path, dict):
            self.config = config_path
        else:
            self.config = self._load_config(config_path)
        # Handle nested config structure
        if 'knowledge_base' in self.config and 'vectordb' in self.config['knowledge_base']:
            self.vectordb_config = self.config['knowledge_base']['vectordb']
            # Get the vectorstore path from knowledge_base level, not from vectordb
            vectorstore_path = self.config['knowledge_base'].get('vectorstore_path', 'knowledge_base/vectorstore')
        else:
            self.vectordb_config = self.config.get('vectordb', {})
            # Fallback for old config format
            vectorstore_path = self.vectordb_config.get('path', 'knowledge_base/vectorstore')
            
        # Get dimension with fallback
        embeddings_config = self.config.get('models', {}).get('embeddings', {})
        self.dimension = embeddings_config.get('dimension', 384)  # Default to 384 (BGE-small)
        
        self.index = None
        self.metadata = []  # Store document metadata
        self.index_path = Path(vectorstore_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        logger.info("VectorStore initialized")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def create_index(self, dimension: Optional[int] = None) -> None:
        """
        Create a new FAISS index.
        
        Args:
            dimension: Embedding dimension (uses config if not provided)
        """
        if dimension is None:
            dimension = self.dimension
        
        index_type = self.vectordb_config.get('index_type', 'IndexFlatL2')
        
        try:
            if index_type == 'IndexFlatL2':
                self.index = faiss.IndexFlatL2(dimension)
            elif index_type == 'IndexFlatIP':  # Inner product (for cosine similarity with normalized vectors)
                self.index = faiss.IndexFlatIP(dimension)
            elif index_type == 'IndexIVFFlat':
                # For larger datasets
                quantizer = faiss.IndexFlatL2(dimension)
                self.index = faiss.IndexIVFFlat(quantizer, dimension, 100)  # 100 clusters
            else:
                logger.warning(f"Unknown index type '{index_type}', using IndexFlatL2")
                self.index = faiss.IndexFlatL2(dimension)
            
            self.metadata = []
            logger.info(f"Created FAISS index: {index_type} (dimension={dimension})")
        
        except Exception as e:
            logger.error(f"Failed to create index: {e}")
            raise
    
    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict]
    ) -> None:
        """
        Add embeddings to the index.
        
        Args:
            embeddings: Numpy array of embeddings (shape: [n, dimension])
            metadata: List of metadata dictionaries for each embedding
        """
        if self.index is None:
            self.create_index()
        
        try:
            # Ensure embeddings are float32
            if embeddings.dtype != np.float32:
                embeddings = embeddings.astype(np.float32)
            
            # Ensure 2D array
            if len(embeddings.shape) == 1:
                embeddings = embeddings.reshape(1, -1)
            
            # Train index if needed (for IVF indices)
            if isinstance(self.index, faiss.IndexIVFFlat) and not self.index.is_trained:
                logger.info("Training IVF index...")
                self.index.train(embeddings)
            
            # Add to index
            self.index.add(embeddings)
            self.metadata.extend(metadata)
            
            logger.info(f"Added {len(embeddings)} embeddings to index (total: {self.index.ntotal})")
        
        except Exception as e:
            logger.error(f"Error adding embeddings: {e}")
            raise
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[Dict, float]]:
        """
        Search for similar embeddings.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
        
        Returns:
            List of (metadata, distance) tuples
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("Index is empty")
            return []
        
        try:
            # Ensure query is float32 and 2D
            if query_embedding.dtype != np.float32:
                query_embedding = query_embedding.astype(np.float32)
            
            if len(query_embedding.shape) == 1:
                query_embedding = query_embedding.reshape(1, -1)
            
            # Search
            distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
            
            # Format results
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx != -1 and idx < len(self.metadata):  # Valid index
                    results.append((self.metadata[idx], float(dist)))
            
            logger.info(f"Found {len(results)} results")
            return results
        
        except Exception as e:
            logger.error(f"Error during search: {e}")
            raise
    
    def save(self, path: Optional[str] = None) -> None:
        """
        Save the index and metadata to disk.
        
        Args:
            path: Directory path to save to (uses config path if not provided)
        """
        if self.index is None:
            logger.warning("No index to save")
            return
        
        if path is None:
            path = self.index_path
        else:
            path = Path(path)
        
        path.mkdir(parents=True, exist_ok=True)
        
        try:
            # Save FAISS index
            index_file = path / "faiss_index.bin"
            faiss.write_index(self.index, str(index_file))
            
            # Save metadata
            metadata_file = path / "metadata.pkl"
            with open(metadata_file, 'wb') as f:
                pickle.dump(self.metadata, f)
            
            logger.info(f"Saved index to {path}")
        
        except Exception as e:
            logger.error(f"Error saving index: {e}")
            raise
    
    def load(self, path: Optional[str] = None) -> None:
        """
        Load the index and metadata from disk.
        
        Args:
            path: Directory path to load from (uses config path if not provided)
        """
        if path is None:
            path = self.index_path
        else:
            path = Path(path)
        
        index_file = path / "faiss_index.bin"
        metadata_file = path / "metadata.pkl"
        
        if not index_file.exists():
            logger.warning(f"Index file not found: {index_file}")
            self.create_index()
            return
        
        try:
            # Load FAISS index
            self.index = faiss.read_index(str(index_file))
            
            # Load metadata
            if metadata_file.exists():
                with open(metadata_file, 'rb') as f:
                    self.metadata = pickle.load(f)
            else:
                self.metadata = []
            
            logger.info(f"Loaded index from {path} ({self.index.ntotal} vectors)")
        
        except Exception as e:
            logger.error(f"Error loading index: {e}")
            raise
    
    def delete_by_id(self, doc_ids: List[str]) -> None:
        """
        Delete documents by ID.
        Note: FAISS doesn't support deletion, so we need to rebuild the index.
        
        Args:
            doc_ids: List of document IDs to delete
        """
        logger.warning("Deleting from FAISS requires rebuilding the index")
        
        # Filter out metadata
        new_metadata = [m for m in self.metadata if m.get('id') not in doc_ids]
        
        if len(new_metadata) == len(self.metadata):
            logger.info("No documents deleted")
            return
        
        # Rebuild index (this requires re-embedding, which we can't do here)
        # For now, just update metadata
        logger.warning("Index rebuild not implemented. Metadata updated but vectors remain.")
        self.metadata = new_metadata
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'total_vectors': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'index_type': type(self.index).__name__ if self.index else None,
            'metadata_count': len(self.metadata)
        }
    
    def clear(self) -> None:
        """Clear the index and metadata."""
        self.create_index()
        logger.info("Cleared vector store")
