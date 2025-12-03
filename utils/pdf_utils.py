"""PDF processing utilities for the neuro-symbolic AI system."""

from pathlib import Path
from typing import Optional, List
import PyPDF2
from utils.logging import get_logger

logger = get_logger(__name__)


def extract_text_from_pdf(pdf_path: str, page_range: Optional[tuple] = None) -> str:
    """
    Extract text from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        page_range: Optional tuple of (start_page, end_page) to extract specific pages
                   Pages are 0-indexed
    
    Returns:
        Extracted text from the PDF
    
    Raises:
        FileNotFoundError: If PDF file doesn't exist
        Exception: If PDF cannot be read
    """
    pdf_file = Path(pdf_path)
    
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    try:
        text_content = []
        
        with open(pdf_file, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            num_pages = len(pdf_reader.pages)
            
            logger.info(f"Processing PDF: {pdf_path} ({num_pages} pages)")
            
            # Determine page range
            if page_range:
                start_page, end_page = page_range
                start_page = max(0, start_page)
                end_page = min(num_pages, end_page)
            else:
                start_page = 0
                end_page = num_pages
            
            # Extract text from each page
            for page_num in range(start_page, end_page):
                try:
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    
                    if text.strip():
                        text_content.append(f"--- Page {page_num + 1} ---\n{text}")
                    
                except Exception as e:
                    logger.warning(f"Failed to extract text from page {page_num + 1}: {e}")
                    continue
        
        full_text = "\n\n".join(text_content)
        logger.info(f"Extracted {len(full_text)} characters from PDF")
        
        return full_text
    
    except Exception as e:
        logger.error(f"Error reading PDF {pdf_path}: {e}")
        raise


def get_pdf_metadata(pdf_path: str) -> dict:
    """
    Extract metadata from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
    
    Returns:
        Dictionary containing PDF metadata
    """
    pdf_file = Path(pdf_path)
    
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    try:
        with open(pdf_file, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            metadata = pdf_reader.metadata
            
            return {
                'title': metadata.get('/Title', 'Unknown'),
                'author': metadata.get('/Author', 'Unknown'),
                'subject': metadata.get('/Subject', 'Unknown'),
                'creator': metadata.get('/Creator', 'Unknown'),
                'producer': metadata.get('/Producer', 'Unknown'),
                'num_pages': len(pdf_reader.pages),
            }
    
    except Exception as e:
        logger.error(f"Error reading PDF metadata {pdf_path}: {e}")
        return {}


def split_pdf_by_pages(pdf_path: str, pages_per_chunk: int = 10) -> List[str]:
    """
    Split PDF text into chunks by page groups.
    
    Args:
        pdf_path: Path to the PDF file
        pages_per_chunk: Number of pages per chunk
    
    Returns:
        List of text chunks, each containing text from pages_per_chunk pages
    """
    pdf_file = Path(pdf_path)
    
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    chunks = []
    
    try:
        with open(pdf_file, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            num_pages = len(pdf_reader.pages)
            
            for start_page in range(0, num_pages, pages_per_chunk):
                end_page = min(start_page + pages_per_chunk, num_pages)
                chunk_text = extract_text_from_pdf(pdf_path, (start_page, end_page))
                
                if chunk_text.strip():
                    chunks.append(chunk_text)
        
        logger.info(f"Split PDF into {len(chunks)} chunks")
        return chunks
    
    except Exception as e:
        logger.error(f"Error splitting PDF {pdf_path}: {e}")
        raise


def is_pdf_encrypted(pdf_path: str) -> bool:
    """
    Check if a PDF file is encrypted.
    
    Args:
        pdf_path: Path to the PDF file
    
    Returns:
        True if PDF is encrypted, False otherwise
    """
    pdf_file = Path(pdf_path)
    
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    try:
        with open(pdf_file, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            return pdf_reader.is_encrypted
    
    except Exception as e:
        logger.error(f"Error checking PDF encryption {pdf_path}: {e}")
        return False
