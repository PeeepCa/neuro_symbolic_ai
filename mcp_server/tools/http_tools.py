"""HTTP tools for MCP server."""

import requests
from typing import Dict, Optional, Any
from bs4 import BeautifulSoup
from mcp_server.server import mcp_tool
from utils.logging import get_logger

logger = get_logger(__name__)


@mcp_tool(name="http_get")
def http_get(url: str, headers: Optional[Dict] = None, timeout: int = 30) -> Dict[str, Any]:
    """
    Make an HTTP GET request.
    
    Args:
        url: URL to request
        headers: Optional HTTP headers
        timeout: Request timeout in seconds
    
    Returns:
        Response data
    """
    try:
        logger.info(f"Making GET request to: {url}")
        
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        
        return {
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "content": response.text,
            "url": response.url
        }
    
    except Exception as e:
        logger.error(f"Error making GET request to {url}: {e}")
        raise


@mcp_tool(name="http_post")
def http_post(
    url: str,
    data: Optional[Dict] = None,
    json: Optional[Dict] = None,
    headers: Optional[Dict] = None,
    timeout: int = 30
) -> Dict[str, Any]:
    """
    Make an HTTP POST request.
    
    Args:
        url: URL to request
        data: Form data to send
        json: JSON data to send
        headers: Optional HTTP headers
        timeout: Request timeout in seconds
    
    Returns:
        Response data
    """
    try:
        logger.info(f"Making POST request to: {url}")
        
        response = requests.post(
            url,
            data=data,
            json=json,
            headers=headers,
            timeout=timeout
        )
        response.raise_for_status()
        
        return {
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "content": response.text,
            "url": response.url
        }
    
    except Exception as e:
        logger.error(f"Error making POST request to {url}: {e}")
        raise


@mcp_tool(name="fetch_webpage")
def fetch_webpage(url: str, extract_text: bool = True) -> Dict[str, Any]:
    """
    Fetch and parse a webpage.
    
    Args:
        url: URL of the webpage
        extract_text: Whether to extract text content
    
    Returns:
        Webpage data
    """
    try:
        logger.info(f"Fetching webpage: {url}")
        
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        result = {
            "url": response.url,
            "status_code": response.status_code,
            "html": response.text
        }
        
        if extract_text:
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Extract title
            title = soup.find('title')
            result["title"] = title.string if title else ""
            
            # Extract text content
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
            
            result["text"] = text
        
        logger.info(f"Fetched webpage: {url}")
        return result
    
    except Exception as e:
        logger.error(f"Error fetching webpage {url}: {e}")
        raise


@mcp_tool(name="download_file")
def download_file(url: str, save_path: str) -> Dict[str, Any]:
    """
    Download a file from a URL.
    
    Args:
        url: URL of the file
        save_path: Path to save the file
    
    Returns:
        Download result
    """
    try:
        logger.info(f"Downloading file from: {url}")
        
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        
        from pathlib import Path
        save_file = Path(save_path)
        save_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_file, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        file_size = save_file.stat().st_size
        
        logger.info(f"Downloaded file: {save_path} ({file_size} bytes)")
        
        return {
            "success": True,
            "url": url,
            "save_path": str(save_file),
            "size": file_size
        }
    
    except Exception as e:
        logger.error(f"Error downloading file from {url}: {e}")
        raise
