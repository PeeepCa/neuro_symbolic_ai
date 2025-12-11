"""
Enhanced knowledge base ingestion with injection and update APIs.

Adds:
- Direct knowledge injection
- Knowledge update by document ID
- Enhanced RAG pipeline integration
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import logging
import hashlib
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class KnowledgeInjection:
    """
    Knowledge injection and update functionality.
    
    Extends DocumentIngestion with direct injection capabilities.
    """
    
    def __init__(self, document_ingestion):
        """
        Initialize knowledge injection.
        
        Args:
            document_ingestion: DocumentIngestion instance
        """
        self.doc_ingestion = document_ingestion
        self.injected_docs = {}  # Track injected documents
        self.metadata_file = Path('knowledge_base/injected_metadata.json')
        self._load_metadata()
    
    def _load_metadata(self):
        """Load metadata for injected documents."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                self.injected_docs = json.load(f)
    
    def _save_metadata(self):
        """Save metadata for injected documents."""
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.metadata_file, 'w') as f:
            json.dump(self.injected_docs, f, indent=2)
    
    def inject_knowledge(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        source: str = "direct_injection"
    ) -> Dict[str, Any]:
        """
        Inject knowledge directly into the knowledge base.
        
        Args:
            content: Text content to inject
            metadata: Optional metadata
            source: Source identifier
            
        Returns:
            Injection result with doc_id and chunks
        """
        try:
            # Generate document ID
            doc_id = hashlib.md5(content.encode()).hexdigest()[:16]
            
            # Prepare metadata
            full_metadata = {
                'doc_id': doc_id,
                'source': source,
                'injected_at': datetime.now().isoformat(),
                'content_length': len(content),
                **(metadata or {})
            }
            
            # Chunk the content
            chunks = self.doc_ingestion._chunk_text(content)
            
            # Create embeddings and add to vector store
            for i, chunk in enumerate(chunks):
                chunk_metadata = {
                    **full_metadata,
                    'chunk_id': i,
                    'chunk_text': chunk
                }
                
                # Add to vector store
                self.doc_ingestion.vectorstore.add_documents([chunk], [chunk_metadata])
            
            # Save metadata
            self.injected_docs[doc_id] = full_metadata
            self._save_metadata()
            
            logger.info(f"Injected knowledge: {doc_id} ({len(chunks)} chunks)")
            
            return {
                'success': True,
                'doc_id': doc_id,
                'chunks': len(chunks),
                'metadata': full_metadata
            }
        
        except Exception as e:
            logger.error(f"Failed to inject knowledge: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def update_knowledge(
        self,
        doc_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Update existing knowledge by document ID.
        
        Args:
            doc_id: Document ID to update
            content: New content
            metadata: Optional new metadata
            
        Returns:
            Update result
        """
        try:
            # Check if document exists
            if doc_id not in self.injected_docs:
                return {
                    'success': False,
                    'error': f'Document {doc_id} not found'
                }
            
            # Delete old version
            self.delete_knowledge(doc_id)
            
            # Inject new version
            result = self.inject_knowledge(
                content=content,
                metadata=metadata,
                source=self.injected_docs.get(doc_id, {}).get('source', 'updated')
            )
            
            if result['success']:
                logger.info(f"Updated knowledge: {doc_id}")
            
            return result
        
        except Exception as e:
            logger.error(f"Failed to update knowledge: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def delete_knowledge(self, doc_id: str) -> Dict[str, Any]:
        """
        Delete knowledge by document ID.
        
        Args:
            doc_id: Document ID to delete
            
        Returns:
            Deletion result
        """
        try:
            if doc_id not in self.injected_docs:
                return {
                    'success': False,
                    'error': f'Document {doc_id} not found'
                }
            
            # Remove from vector store (if supported)
            # Note: FAISS doesn't support deletion by ID easily
            # This is a placeholder - actual implementation depends on vector store
            
            # Remove from metadata
            del self.injected_docs[doc_id]
            self._save_metadata()
            
            logger.info(f"Deleted knowledge: {doc_id}")
            
            return {
                'success': True,
                'doc_id': doc_id
            }
        
        except Exception as e:
            logger.error(f"Failed to delete knowledge: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def list_injected(self) -> List[Dict[str, Any]]:
        """
        List all injected documents.
        
        Returns:
            List of document metadata
        """
        return list(self.injected_docs.values())
    
    def get_metadata(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a document.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document metadata or None
        """
        return self.injected_docs.get(doc_id)
