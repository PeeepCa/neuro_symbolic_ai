"""Document ingestion pipeline for knowledge base."""

from pathlib import Path
from typing import List, Dict, Optional, Union
import yaml
from docx import Document as DocxDocument
import markdown
from utils.logging import get_logger
from utils.pdf_utils import extract_text_from_pdf
from utils.text_utils import chunk_text, clean_text
from model_services.ocr_service import OCRService
from models.embeddings.embedding_service import EmbeddingService
from knowledge_base.vectorstore import VectorStore
import uuid

logger = get_logger(__name__)


class DocumentIngestion:
    """Pipeline for ingesting documents into the knowledge base."""
    
    def __init__(self, config_path: Union[str, Dict] = "configs/runtime.yaml"):
        """
        Initialize the document ingestion pipeline.
        
        Args:
            config_path: Path to configuration file OR configuration dictionary
        """
        if isinstance(config_path, dict):
            self.config = config_path
        else:
            self.config = self._load_config(config_path)
            
        self.kb_config = self.config['knowledge_base']
        self.documents_path = Path(self.kb_config['documents_path'])
        self.documents_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize services
        self.embedding_service = EmbeddingService(config_path)
        self.vector_store = VectorStore(config_path)
        self.ocr_service = None  # Lazy load
        
        # Load existing index
        try:
            self.vector_store.load()
        except:
            logger.info("No existing index found, will create new one")
        
        logger.info("DocumentIngestion initialized")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_ocr_service(self) -> OCRService:
        """Lazy load OCR service."""
        if self.ocr_service is None:
            self.ocr_service = OCRService()
        return self.ocr_service
    
    def extract_text_from_file(self, file_path: str) -> str:
        """
        Extract text from a file based on its type.
        
        Args:
            file_path: Path to the file
        
        Returns:
            Extracted text
        """
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        try:
            if extension == '.pdf':
                return extract_text_from_pdf(str(file_path))
            
            elif extension == '.docx':
                doc = DocxDocument(file_path)
                return '\n\n'.join([para.text for para in doc.paragraphs if para.text.strip()])
            
            elif extension == '.md':
                with open(file_path, 'r', encoding='utf-8') as f:
                    md_text = f.read()
                # Convert markdown to plain text
                html = markdown.markdown(md_text)
                # Simple HTML tag removal
                import re
                text = re.sub('<[^<]+?>', '', html)
                return text
            
            elif extension == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            
            elif extension in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
                # Use OCR for images
                ocr_service = self._get_ocr_service()
                result = ocr_service.extract_text(str(file_path))
                return result['text']
            
            else:
                logger.warning(f"Unsupported file type: {extension}")
                return ""
        
        except Exception as e:
            logger.error(f"Error extracting text from {file_path}: {e}")
            return ""
    
    def ingest_file(
        self,
        file_path: str,
        metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Ingest a single file into the knowledge base.
        
        Args:
            file_path: Path to the file
            metadata: Optional metadata to associate with the document
        
        Returns:
            Dictionary with ingestion results
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        logger.info(f"Ingesting file: {file_path}")
        
        # Extract text
        text = self.extract_text_from_file(str(file_path))
        
        if not text.strip():
            logger.warning(f"No text extracted from {file_path}")
            return {
                'success': False,
                'file': str(file_path),
                'error': 'No text extracted'
            }
        
        # Clean text
        text = clean_text(text)
        
        # Chunk text
        chunk_size = self.kb_config.get('chunk_size', 512)
        chunk_overlap = self.kb_config.get('chunk_overlap', 50)
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        logger.info(f"Split document into {len(chunks)} chunks")
        
        # Generate embeddings
        embeddings = self.embedding_service.embed_documents(chunks, show_progress=True)
        
        # Prepare metadata
        doc_id = str(uuid.uuid4())
        base_metadata = {
            'id': doc_id,
            'file_path': str(file_path),
            'file_name': file_path.name,
            'file_type': file_path.suffix,
            'total_chunks': len(chunks)
        }
        
        if metadata:
            base_metadata.update(metadata)
        
        # Create metadata for each chunk
        chunk_metadata = []
        for i, chunk in enumerate(chunks):
            chunk_meta = base_metadata.copy()
            chunk_meta.update({
                'chunk_id': i,
                'text': chunk
            })
            chunk_metadata.append(chunk_meta)
        
        # Add to vector store
        self.vector_store.add_embeddings(embeddings, chunk_metadata)
        
        # Save vector store
        self.vector_store.save()
        
        logger.info(f"Successfully ingested {file_path}")
        
        return {
            'success': True,
            'file': str(file_path),
            'doc_id': doc_id,
            'chunks': len(chunks),
            'characters': len(text)
        }
    
    def ingest_text(
        self,
        text: str,
        metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Ingest raw text into the knowledge base.
        
        Args:
            text: Text to ingest
            metadata: Optional metadata
        
        Returns:
            Dictionary with ingestion results
        """
        logger.info("Ingesting raw text")
        
        # Clean text
        text = clean_text(text)
        
        # Chunk text
        chunk_size = self.kb_config.get('chunk_size', 512)
        chunk_overlap = self.kb_config.get('chunk_overlap', 50)
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        # Generate embeddings
        embeddings = self.embedding_service.embed_documents(chunks)
        
        # Prepare metadata
        doc_id = str(uuid.uuid4())
        base_metadata = {
            'id': doc_id,
            'source': 'raw_text',
            'total_chunks': len(chunks)
        }
        
        if metadata:
            base_metadata.update(metadata)
        
        # Create metadata for each chunk
        chunk_metadata = []
        for i, chunk in enumerate(chunks):
            chunk_meta = base_metadata.copy()
            chunk_meta.update({
                'chunk_id': i,
                'text': chunk
            })
            chunk_metadata.append(chunk_meta)
        
        # Add to vector store
        self.vector_store.add_embeddings(embeddings, chunk_metadata)
        self.vector_store.save()
        
        return {
            'success': True,
            'doc_id': doc_id,
            'chunks': len(chunks),
            'characters': len(text)
        }
    
    def ingest_directory(
        self,
        directory_path: str,
        recursive: bool = True
    ) -> List[Dict]:
        """
        Ingest all supported files from a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to recursively process subdirectories
        
        Returns:
            List of ingestion results
        """
        directory = Path(directory_path)
        
        if not directory.exists() or not directory.is_dir():
            raise ValueError(f"Invalid directory: {directory_path}")
        
        supported_formats = self.kb_config.get('supported_formats', [])
        results = []
        
        # Get all files
        if recursive:
            files = directory.rglob('*')
        else:
            files = directory.glob('*')
        
        # Filter supported files
        supported_files = [
            f for f in files
            if f.is_file() and f.suffix[1:].lower() in supported_formats
        ]
        
        logger.info(f"Found {len(supported_files)} supported files in {directory_path}")
        
        # Ingest each file
        for file_path in supported_files:
            try:
                result = self.ingest_file(str(file_path))
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to ingest {file_path}: {e}")
                results.append({
                    'success': False,
                    'file': str(file_path),
                    'error': str(e)
                })
        
        return results
    
    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> List[Dict]:
        """
        Search the knowledge base.
        
        Args:
            query: Search query
            top_k: Number of results to return
        
        Returns:
            List of search results with metadata and scores
        """
        # Generate query embedding
        query_embedding = self.embedding_service.embed_query(query)
        
        # Search vector store
        results = self.vector_store.search(query_embedding, top_k=top_k)
        
        # Format results
        formatted_results = []
        for metadata, distance in results:
            formatted_results.append({
                'text': metadata.get('text', ''),
                'metadata': metadata,
                'score': 1.0 / (1.0 + distance)  # Convert distance to similarity score
            })
        
        return formatted_results
    
    def get_stats(self) -> Dict:
        """Get statistics about the knowledge base."""
        return self.vector_store.get_stats()
