"""File system tools for MCP server."""

from pathlib import Path
from typing import List, Optional
import glob
from mcp_server.server import mcp_tool
from utils.logging import get_logger

logger = get_logger(__name__)


@mcp_tool(name="read_file")
def read_file(path: str, encoding: str = "utf-8") -> str:
    """
    Read contents of a file.
    
    Args:
        path: Path to the file
        encoding: File encoding (default: utf-8)
    
    Returns:
        File contents as string
    """
    try:
        file_path = Path(path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        with open(file_path, 'r', encoding=encoding) as f:
            content = f.read()
        
        logger.info(f"Read file: {path} ({len(content)} characters)")
        return content
    
    except Exception as e:
        logger.error(f"Error reading file {path}: {e}")
        raise


@mcp_tool(name="write_file")
def write_file(path: str, content: str, encoding: str = "utf-8", append: bool = False) -> dict:
    """
    Write content to a file.
    
    Args:
        path: Path to the file
        content: Content to write
        encoding: File encoding (default: utf-8)
        append: Whether to append to existing file
    
    Returns:
        Dictionary with operation result
    """
    try:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        mode = 'a' if append else 'w'
        
        with open(file_path, mode, encoding=encoding) as f:
            f.write(content)
        
        logger.info(f"Wrote to file: {path} ({len(content)} characters)")
        
        return {
            "success": True,
            "path": str(file_path),
            "bytes_written": len(content.encode(encoding))
        }
    
    except Exception as e:
        logger.error(f"Error writing file {path}: {e}")
        raise


@mcp_tool(name="list_directory")
def list_directory(path: str, pattern: Optional[str] = None, recursive: bool = False) -> List[dict]:
    """
    List contents of a directory.
    
    Args:
        path: Directory path
        pattern: Optional glob pattern to filter files
        recursive: Whether to list recursively
    
    Returns:
        List of file/directory information
    """
    try:
        dir_path = Path(path)
        
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        
        if not dir_path.is_dir():
            raise ValueError(f"Not a directory: {path}")
        
        # Get files
        if recursive:
            if pattern:
                files = dir_path.rglob(pattern)
            else:
                files = dir_path.rglob('*')
        else:
            if pattern:
                files = dir_path.glob(pattern)
            else:
                files = dir_path.glob('*')
        
        # Format results
        results = []
        for file in files:
            results.append({
                "name": file.name,
                "path": str(file),
                "is_file": file.is_file(),
                "is_dir": file.is_dir(),
                "size": file.stat().st_size if file.is_file() else None
            })
        
        logger.info(f"Listed directory: {path} ({len(results)} items)")
        return results
    
    except Exception as e:
        logger.error(f"Error listing directory {path}: {e}")
        raise


@mcp_tool(name="search_files")
def search_files(directory: str, pattern: str, content_search: Optional[str] = None) -> List[dict]:
    """
    Search for files matching a pattern.
    
    Args:
        directory: Directory to search in
        pattern: Glob pattern for file names
        content_search: Optional string to search within files
    
    Returns:
        List of matching files
    """
    try:
        dir_path = Path(directory)
        
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        # Find files matching pattern
        matching_files = list(dir_path.rglob(pattern))
        
        results = []
        
        for file in matching_files:
            if not file.is_file():
                continue
            
            file_info = {
                "path": str(file),
                "name": file.name,
                "size": file.stat().st_size
            }
            
            # Search content if requested
            if content_search:
                try:
                    with open(file, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                        if content_search.lower() in content.lower():
                            file_info["content_match"] = True
                            results.append(file_info)
                except:
                    pass
            else:
                results.append(file_info)
        
        logger.info(f"Found {len(results)} matching files")
        return results
    
    except Exception as e:
        logger.error(f"Error searching files: {e}")
        raise


@mcp_tool(name="delete_file")
def delete_file(path: str) -> dict:
    """
    Delete a file.
    
    Args:
        path: Path to the file
    
    Returns:
        Operation result
    """
    try:
        file_path = Path(path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        file_path.unlink()
        
        logger.info(f"Deleted file: {path}")
        
        return {
            "success": True,
            "path": str(file_path)
        }
    
    except Exception as e:
        logger.error(f"Error deleting file {path}: {e}")
        raise
