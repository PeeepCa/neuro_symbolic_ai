"""Text processing utilities for the neuro-symbolic AI system."""

import re
from typing import List, Optional
from utils.logging import get_logger

logger = get_logger(__name__)


def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Input text to clean
    
    Returns:
        Cleaned text
    """
    # Remove multiple whitespaces
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s\.,!?;:\-\(\)\[\]{}\'\"]+', '', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    separator: str = "\n\n"
) -> List[str]:
    """
    Split text into chunks with optional overlap.
    
    Args:
        text: Input text to chunk
        chunk_size: Maximum size of each chunk (in characters)
        chunk_overlap: Number of characters to overlap between chunks
        separator: Preferred separator for splitting (e.g., paragraph breaks)
    
    Returns:
        List of text chunks
    """
    if not text:
        return []
    
    # First try to split by separator
    if separator in text:
        segments = text.split(separator)
    else:
        # Fall back to sentence splitting
        segments = re.split(r'(?<=[.!?])\s+', text)
    
    chunks = []
    current_chunk = ""
    
    for segment in segments:
        # If adding this segment would exceed chunk_size
        if len(current_chunk) + len(segment) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
                # Start new chunk with overlap
                if chunk_overlap > 0:
                    overlap_text = current_chunk[-chunk_overlap:]
                    current_chunk = overlap_text + " " + segment
                else:
                    current_chunk = segment
            else:
                # Segment itself is larger than chunk_size, split it
                for i in range(0, len(segment), chunk_size - chunk_overlap):
                    chunks.append(segment[i:i + chunk_size].strip())
                current_chunk = ""
        else:
            if current_chunk:
                current_chunk += " " + segment
            else:
                current_chunk = segment
    
    # Add the last chunk
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    logger.debug(f"Split text into {len(chunks)} chunks")
    return chunks


def count_tokens(text: str, approximate: bool = True) -> int:
    """
    Count tokens in text.
    
    Args:
        text: Input text
        approximate: If True, use simple approximation (words * 1.3)
                    If False, would use actual tokenizer (not implemented here)
    
    Returns:
        Approximate token count
    """
    if approximate:
        # Simple approximation: split by whitespace and multiply by 1.3
        # (accounts for subword tokenization)
        words = len(text.split())
        return int(words * 1.3)
    else:
        # For actual token counting, you'd need to load a tokenizer
        # This is left as a placeholder for future implementation
        raise NotImplementedError("Exact token counting requires a tokenizer")


def truncate_text(text: str, max_tokens: int = 512) -> str:
    """
    Truncate text to a maximum number of tokens.
    
    Args:
        text: Input text
        max_tokens: Maximum number of tokens
    
    Returns:
        Truncated text
    """
    current_tokens = count_tokens(text)
    
    if current_tokens <= max_tokens:
        return text
    
    # Approximate character count needed
    ratio = max_tokens / current_tokens
    target_chars = int(len(text) * ratio)
    
    # Truncate and try to end at a sentence boundary
    truncated = text[:target_chars]
    
    # Find last sentence ending
    last_period = max(
        truncated.rfind('.'),
        truncated.rfind('!'),
        truncated.rfind('?')
    )
    
    if last_period > target_chars * 0.8:  # If we found a sentence ending reasonably close
        truncated = truncated[:last_period + 1]
    
    return truncated.strip()


def extract_keywords(text: str, top_k: int = 10) -> List[str]:
    """
    Extract keywords from text using simple frequency analysis.
    
    Args:
        text: Input text
        top_k: Number of top keywords to return
    
    Returns:
        List of keywords
    """
    # Simple keyword extraction based on word frequency
    # Remove common stop words
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
        'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
        'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that',
        'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'
    }
    
    # Tokenize and count
    words = re.findall(r'\b[a-z]+\b', text.lower())
    word_freq = {}
    
    for word in words:
        if word not in stop_words and len(word) > 3:
            word_freq[word] = word_freq.get(word, 0) + 1
    
    # Sort by frequency
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    
    return [word for word, _ in sorted_words[:top_k]]


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace in text.
    
    Args:
        text: Input text
    
    Returns:
        Text with normalized whitespace
    """
    # Replace multiple spaces with single space
    text = re.sub(r' +', ' ', text)
    
    # Replace multiple newlines with double newline
    text = re.sub(r'\n\n+', '\n\n', text)
    
    # Remove spaces before punctuation
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    
    return text.strip()
