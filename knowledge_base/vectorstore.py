"""ChromaDB vector store for efficient similarity search with native deletion support."""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Union
import yaml
import uuid
from utils.logging import get_logger

logger = get_logger(__name__)


class VectorStore:
    """ChromaDB-based vector store for document embeddings with native CRUD support."""
    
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
            vectorstore_path = self.config['knowledge_base'].get('vectorstore_path', 'knowledge_base/vectorstore')
        else:
            self.vectordb_config = self.config.get('vectordb', {})
            vectorstore_path = self.vectordb_config.get('path', 'knowledge_base/vectorstore')
            
        # Get dimension with fallback
        embeddings_config = self.config.get('models', {}).get('embeddings', {})
        self.dimension = embeddings_config.get('dimension', 384)
        
        # Set up ChromaDB path
        self.persist_path = Path(vectorstore_path)
        self.persist_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        self.collection_name = "documents"
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        logger.info(f"ChromaDB VectorStore initialized at {self.persist_path}")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def create_index(self, dimension: Optional[int] = None) -> None:
        """
        Create/reset the collection.
        
        Args:
            dimension: Embedding dimension (not needed for ChromaDB but kept for API compatibility)
        """
        # Delete and recreate collection
        try:
            self.client.delete_collection(self.collection_name)
        except:
            pass
        
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        logger.info(f"Created new ChromaDB collection: {self.collection_name}")
    
    def add_embeddings(
        self,
        embeddings: "np.ndarray",
        metadata: List[Dict]
    ) -> None:
        """
        Add embeddings to the collection.
        
        Args:
            embeddings: Numpy array of embeddings (shape: [n, dimension])
            metadata: List of metadata dictionaries for each embedding
        """
        try:
            import numpy as np
            
            # Ensure embeddings are float32 list
            if hasattr(embeddings, 'tolist'):
                embeddings_list = embeddings.astype(np.float32).tolist()
            else:
                embeddings_list = embeddings
            
            # Ensure 2D
            if len(embeddings_list) > 0 and not isinstance(embeddings_list[0], list):
                embeddings_list = [embeddings_list]
            
            # Generate IDs and extract documents
            ids = []
            documents = []
            metadatas = []
            
            for i, meta in enumerate(metadata):
                # Use provided ID or generate one
                doc_id = meta.get('id') or meta.get('doc_id') or str(uuid.uuid4())
                chunk_id = meta.get('chunk_id', i)
                unique_id = f"{doc_id}_{chunk_id}"
                
                ids.append(unique_id)
                documents.append(meta.get('text', ''))
                
                # Clean metadata (ChromaDB only accepts str, int, float, bool)
                clean_meta = {}
                for k, v in meta.items():
                    # FIRST: Normalize id/doc_id to ensure doc_id is always set
                    if k in ('doc_id', 'id'):
                        clean_meta['doc_id'] = str(v)
                    elif k != 'text' and isinstance(v, (str, int, float, bool)):
                        clean_meta[k] = v
                metadatas.append(clean_meta)
            
            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                documents=documents,
                metadatas=metadatas
            )
            
            logger.info(f"Added {len(embeddings_list)} embeddings to collection (total: {self.collection.count()})")
        
        except Exception as e:
            logger.error(f"Error adding embeddings: {e}")
            raise
    
    def search(
        self,
        query_embedding: "np.ndarray",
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
        if self.collection.count() == 0:
            logger.warning("Collection is empty")
            return []
        
        try:
            import numpy as np
            
            # Ensure query is list
            if hasattr(query_embedding, 'tolist'):
                query_list = query_embedding.astype(np.float32).tolist()
            else:
                query_list = query_embedding
            
            # Ensure 2D
            if not isinstance(query_list[0], list):
                query_list = [query_list]
            
            # Search
            results = self.collection.query(
                query_embeddings=query_list,
                n_results=min(top_k, self.collection.count()),
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            if results and results['ids'] and len(results['ids']) > 0:
                for i, (doc, meta, dist) in enumerate(zip(
                    results['documents'][0],
                    results['metadatas'][0],
                    results['distances'][0]
                )):
                    # Merge document text into metadata
                    full_meta = dict(meta)
                    full_meta['text'] = doc
                    formatted_results.append((full_meta, float(dist)))
            
            logger.info(f"Found {len(formatted_results)} results")
            return formatted_results
        
        except Exception as e:
            logger.error(f"Error during search: {e}")
            raise
    
    def save(self, path: Optional[str] = None) -> None:
        """
        Save is automatic with ChromaDB PersistentClient.
        This method is kept for API compatibility.
        """
        # ChromaDB auto-persists, but we can force a cleanup
        logger.info("ChromaDB auto-persists changes")
    
    def load(self, path: Optional[str] = None) -> None:
        """
        Load is automatic with ChromaDB PersistentClient.
        This method is kept for API compatibility.
        """
        # Refresh collection reference
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"Collection loaded ({self.collection.count()} vectors)")
    
    def delete_by_id(self, doc_ids: List[str]) -> int:
        """
        Delete documents by document ID.
        
        Args:
            doc_ids: List of document IDs to delete
            
        Returns:
            Number of chunks deleted
        """
        try:
            deleted_count = 0
            
            for doc_id in doc_ids:
                # Find all chunks for this document
                results = self.collection.get(
                    where={"doc_id": doc_id},
                    include=[]
                )
                
                if results and results['ids']:
                    self.collection.delete(ids=results['ids'])
                    deleted_count += len(results['ids'])
                    logger.info(f"Deleted {len(results['ids'])} chunks for doc_id: {doc_id}")
            
            return deleted_count
            
        except Exception as e:
            logger.error(f"Error deleting documents: {e}")
            raise
    
    def delete_by_chunk_ids(self, chunk_ids: List[str]) -> int:
        """
        Delete specific chunks by their unique IDs.
        
        Args:
            chunk_ids: List of chunk IDs to delete
            
        Returns:
            Number of chunks deleted
        """
        try:
            self.collection.delete(ids=chunk_ids)
            logger.info(f"Deleted {len(chunk_ids)} chunks")
            return len(chunk_ids)
        except Exception as e:
            logger.error(f"Error deleting chunks: {e}")
            raise
    
    def get_documents(self) -> List[Dict]:
        """
        Get list of unique documents in the collection.
        
        Returns:
            List of document metadata (deduplicated by doc_id)
        """
        try:
            all_items = self.collection.get(include=["metadatas"])
            
            # Deduplicate by doc_id
            docs = {}
            for meta in all_items.get('metadatas', []):
                doc_id = meta.get('doc_id', 'unknown')
                if doc_id not in docs:
                    docs[doc_id] = {
                        'doc_id': doc_id,
                        'filename': meta.get('filename', 'Unknown'),
                        'chunks': 1
                    }
                else:
                    docs[doc_id]['chunks'] += 1
            
            return list(docs.values())
            
        except Exception as e:
            logger.error(f"Error getting documents: {e}")
            return []
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with statistics
        """
        try:
            count = self.collection.count()
            return {
                'total_vectors': count,
                'dimension': self.dimension,
                'index_type': 'ChromaDB',
                'metadata_count': count
            }
        except Exception as e:
            # Collection might have been deleted, recreate it
            logger.warning(f"Collection access failed ({e}), recreating...")
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            return {
                'total_vectors': 0,
                'dimension': self.dimension,
                'index_type': 'ChromaDB',
                'metadata_count': 0
            }
    
    def clear(self) -> None:
        """Clear the collection."""
        self.create_index()
        logger.info("Cleared vector store")
