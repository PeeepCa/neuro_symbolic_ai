"""FastAPI application for the neuro-symbolic AI system."""

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import yaml
import os
import sys
from pathlib import Path
import tempfile
import shutil
import uuid

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logging import setup_logging, get_logger, suppress_third_party_logs
from utils.init_performance import init_performance_settings
from orchestrator.orchestrator_service import OrchestratorService
from knowledge_base.ingest import DocumentIngestion
from model_services.vision_service import VisionService
from model_services.ocr_service import OCRService

# Parse command-line arguments for config path
import argparse

parser = argparse.ArgumentParser(description='Neuro-Symbolic AI REST API')
parser.add_argument(
    '--config',
    type=str,
    default=os.getenv('AI_CONFIG', 'configs/runtime.yaml'),
    help='Path to configuration file (default: configs/runtime.yaml)'
)
args, unknown = parser.parse_known_args()  # Use parse_known_args to allow uvicorn args
config_path = args.config

# Load config
config = {}

def deep_update(base_dict, update_dict):
    """Recursively update base_dict with update_dict."""
    for key, value in update_dict.items():
        if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
            deep_update(base_dict[key], value)
        else:
            base_dict[key] = value
    return base_dict

# 1. Load system config
project_root = Path(__file__).parent.parent
system_config_path = project_root / "configs" / "system.yaml"

if system_config_path.exists():
    with open(system_config_path, 'r') as f:
        loaded = yaml.safe_load(f)
        if loaded:
            config.update(loaded)

# 2. Load runtime config (overrides system)
if not Path(config_path).is_absolute():
    config_path = project_root / config_path

with open(config_path, 'r') as f:
    runtime_config = yaml.safe_load(f)
    if runtime_config:
        deep_update(config, runtime_config)

# Initialize performance settings FIRST (before loading any models)
perf_config = config.get('performance', {})
num_threads = perf_config.get('num_threads', None)
enable_mps_fallback = perf_config.get('enable_mps_fallback', True)

init_performance_settings(num_threads=num_threads, enable_mps_fallback=enable_mps_fallback)

# Initialize logging
logging_config = config['logging']
setup_logging(
    level=logging_config['level'],
    log_file=logging_config.get('file'),
    console_output=logging_config.get('console_output', True),
    colored_output=logging_config.get('colored_output', True)
)
suppress_third_party_logs()

logger = get_logger(__name__)
logger.info(f"Using configuration file: {config_path}")

# Initialize FastAPI app
app = FastAPI(
    title="Neuro-Symbolic AI System",
    description="Modular AI system with specialist models and knowledge base",
    version="1.0.0"
)

# Configure CORS
api_config = config['api']
app.add_middleware(
    CORSMiddleware,
    allow_origins=api_config.get('cors_origins', ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services with config object
orchestrator = OrchestratorService(config)
knowledge_base = DocumentIngestion(config)

# Initialize OCR service
logger.info("Initializing OCR service...")
ocr_service = OCRService()
logger.info(f"OCR service backend: {ocr_service.backend}")

# Eagerly initialize the EasyOCR reader (downloads models on first run)
if ocr_service.backend == "easyocr":
    logger.info("Pre-initializing EasyOCR reader...")
    ocr_service._init_easyocr()
    logger.info("EasyOCR reader ready")

vision_service = VisionService(config)

logger.info(f"FastAPI application initialized with config: {config_path}")


# Shutdown handler to properly clean up llama.cpp models
@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown."""
    logger.info("Shutting down - cleaning up models...")
    try:
        # Close the runtime to avoid llama-cpp-python cleanup errors
        if hasattr(orchestrator, 'runtime') and orchestrator.runtime is not None:
            if hasattr(orchestrator.runtime, 'close'):
                orchestrator.runtime.close()
        logger.info("Cleanup completed successfully")
    except Exception as e:
        logger.debug(f"Cleanup error (can be ignored): {e}")


# Request/Response models
class ChatRequest(BaseModel):
    message: str
    context: Optional[Dict[str, Any]] = None
    show_thoughts: Optional[bool] = False
    history: Optional[List[Dict[str, str]]] = None  # Conversation history


class ChatResponse(BaseModel):
    success: bool
    intent: Optional[str] = None
    result: Any
    thought: Optional[str] = None
    model_name: Optional[str] = None
    model_size: Optional[float] = None  # Size in billions
    error: Optional[str] = None


def extract_model_size(model_name: str) -> Optional[float]:
    """Extract model size in billions from model name."""
    import re
    if not model_name:
        return None
    
    # Match patterns like "0.5B", "1.5B", "3B", "7B", etc.
    match = re.search(r'(\d+\.?\d*)B', model_name, re.IGNORECASE)
    if match:
        return float(match.group(1))
    
    # Fallback size mappings for known models
    size_map = {
        'orchestrator': 1.5,
        'base_model': 1.5,
        'router': 0.5,
        'main': 1.5,
        'fallback': 0.5,
        'code': 1.5,
    }
    return size_map.get(model_name.lower())


class IngestResponse(BaseModel):
    success: bool
    doc_id: Optional[str] = None
    chunks: Optional[int] = None
    error: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


# Routes
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Neuro-Symbolic AI System",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "services": {
            "orchestrator": "ready",
            "knowledge_base": "ready",
            "ocr": "ready",
            "vision": "ready"
        }
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint - routes requests to appropriate specialist models.
    
    Args:
        request: Chat request with message and optional context
    
    Returns:
        Chat response with result
    """
    try:
        logger.info(f"Chat request: {request.message[:100]}...")
        
        # Prepare context with flags
        context = request.context or {}
        if request.show_thoughts:
            context['show_thoughts'] = True
        
        # Include conversation history if provided
        if request.history:
            context['history'] = request.history
            
        result = orchestrator.execute(request.message, context)
        
        # Extract model info
        model_name = result.get('model', 'main')
        model_size = extract_model_size(model_name)
        
        # Try to get actual model name from adapters config if available
        if model_name in ['main', 'fallback', 'code', 'router', 'math', 'summary', 'knowledge']:
            # Load adapters config for model info
            adapters_config_path = config.get('multi_model', {}).get('adapters_config', 'configs/adapters.yaml')
            try:
                with open(adapters_config_path, 'r') as f:
                    adapters_yaml = yaml.safe_load(f) or {}
                adapters = adapters_yaml.get('adapters', {})
                if model_name in adapters:
                    model_id = adapters[model_name].get('model_id', '')
                    if model_id:
                        model_name = model_id.split('/')[-1]  # e.g., "Qwen2.5-1.5B-Instruct"
                        model_size = extract_model_size(model_name)
            except Exception:
                pass  # Fall back to defaults
        
        return ChatResponse(
            success=result.get('success', True),
            intent=result.get('intent'),
            result=result.get('result'),
            thought=result.get('thought'),
            model_name=model_name,
            model_size=model_size,
            error=result.get('error')
        )
    
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


from sse_starlette.sse import EventSourceResponse
import json
import asyncio

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Streaming chat endpoint - sends tokens as Server-Sent Events.
    
    Returns:
        SSE stream of tokens
    """
    async def generate():
        try:
            logger.info(f"Streaming chat request: {request.message[:100]}...")
            
            # Prepare context
            context = request.context or {}
            if request.show_thoughts:
                context['show_thoughts'] = True
            if request.history:
                context['history'] = request.history
            
            # Stream tokens from orchestrator
            for chunk in orchestrator.execute_stream(request.message, context):
                if 'token' in chunk:
                    yield {"event": "token", "data": json.dumps({"event": "token", "token": chunk['token']})}
                    await asyncio.sleep(0)  # Force flush to client
                elif 'model_info' in chunk:
                    model_name = chunk['model_info'].get('name', 'main')
                    model_size = extract_model_size(model_name)
                    yield {"event": "info", "data": json.dumps({
                        "event": "info",
                        "model": model_name,
                        "model_size": model_size
                    })}
                elif 'error' in chunk:
                    yield {"event": "error", "data": json.dumps({"event": "error", "error": chunk['error']})}
                elif 'done' in chunk:
                    model_name = chunk.get('model', 'main')
                    model_size = extract_model_size(model_name)
                    yield {"event": "done", "data": json.dumps({
                        "event": "done",
                        "model": model_name,
                        "model_size": model_size
                    })}
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield {"event": "error", "data": json.dumps({"error": str(e)})}
    
    return EventSourceResponse(generate())


@app.post("/ingest", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """
    Ingest a document into the knowledge base.
    
    Args:
        file: Uploaded file
    
    Returns:
        Ingestion result
    """
    try:
        logger.info(f"Ingesting file: {file.filename}")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        
        # Ingest the file
        result = knowledge_base.ingest_file(tmp_path, metadata={"filename": file.filename})
        
        # Clean up temp file
        Path(tmp_path).unlink()
        
        return IngestResponse(
            success=result['success'],
            doc_id=result.get('doc_id'),
            chunks=result.get('chunks'),
            error=result.get('error')
        )
    
    except Exception as e:
        logger.error(f"Error in ingest endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))



class ReadDocumentResponse(BaseModel):
    success: bool
    response: Optional[str] = None
    method: str  # 'reader_adapter' or 'knowledge_base'
    adapter_used: Optional[str] = None
    chunks: Optional[int] = None
    processing_time: Optional[float] = None
    error: Optional[str] = None


@app.post("/read-document", response_model=ReadDocumentResponse)
async def read_document(
    file: UploadFile = File(...),
    query: str = Form(""),
    timeout: float = Form(60.0)
):
    """
    Read a document using the reader adapter (hybrid approach).
    
    Tries the reader adapter first with a timeout. If it takes too long
    or fails, falls back to KB ingestion.
    
    Args:
        file: Uploaded document file
        query: Optional question about the document
        timeout: Maximum seconds to wait for reader adapter (default: 60)
    
    Returns:
        Document response or KB ingestion status
    """
    try:
        logger.info(f"Read document request: {file.filename}, query: {query[:50] if query else 'none'}...")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        
        # Extract text from document for reader adapter
        # (We need the raw text to pass to the context window)
        text_content = knowledge_base.extract_text_from_file(tmp_path)
        logger.info(f"Extracted {len(text_content)} characters from document")
        
        # Try reader adapter first
        logger.info(f"Attempting reader adapter with {timeout}s timeout...")
        result = orchestrator.read_document_with_adapter(
            document_text=text_content,
            query=query,
            timeout_seconds=timeout
        )
        
        if result.get('success') and not result.get('timed_out'):
            # Reader adapter succeeded
            logger.info(f"Reader adapter succeeded in {result.get('processing_time', 0):.2f}s")
            
            # Clean up temp file
            Path(tmp_path).unlink()
            
            return ReadDocumentResponse(
                success=True,
                response=result.get('response'),
                method='reader_adapter',
                adapter_used=result.get('adapter_used'),
                processing_time=result.get('processing_time')
            )
        
        # Reader adapter failed or timed out - fall back to KB ingestion
        logger.warning(f"Reader adapter failed/timed out, falling back to KB ingestion. Reason: {result.get('error', 'timeout')}")
        
        # Ingest into knowledge base (re-using the same temp file)
        kb_result = knowledge_base.ingest_file(tmp_path, metadata={"filename": file.filename})
        
        # Clean up temp file
        Path(tmp_path).unlink()
        
        if kb_result.get('success'):
            return ReadDocumentResponse(
                success=True,
                response=f"Document added to knowledge base ({kb_result.get('chunks', 0)} chunks). I will answer via RAG.",
                method='knowledge_base',
                chunks=kb_result.get('chunks')
            )
        else:
            return ReadDocumentResponse(
                success=False,
                method='knowledge_base',
                error=kb_result.get('error', 'KB ingestion failed')
            )
    
    except Exception as e:
        logger.error(f"Error in read-document endpoint: {e}")
        # Ensure cleanup
        if 'tmp_path' in locals() and Path(tmp_path).exists():
            Path(tmp_path).unlink()
        raise HTTPException(status_code=500, detail=str(e))


class ExtractTextResponse(BaseModel):
    """Response model for text extraction (without RAG ingestion)."""
    success: bool
    text: Optional[str] = None
    filename: Optional[str] = None
    characters: Optional[int] = None
    error: Optional[str] = None


@app.post("/extract-text", response_model=ExtractTextResponse)
async def extract_text_from_document(file: UploadFile = File(...)):
    """
    Extract text from a document WITHOUT ingesting to the knowledge base.
    
    This is useful for passing document content directly to the AI for
    summarization, Q&A, or other immediate use without saving to RAG.
    
    Args:
        file: Uploaded file (PDF, TXT, MD, DOCX supported)
    
    Returns:
        Extracted text content
    """
    try:
        logger.info(f"Extracting text from: {file.filename}")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        
        # Extract text (no ingestion)
        text = knowledge_base.extract_text_from_file(tmp_path)
        
        # Clean up temp file
        Path(tmp_path).unlink()
        
        if text:
            return ExtractTextResponse(
                success=True,
                text=text,
                filename=file.filename,
                characters=len(text)
            )
        else:
            return ExtractTextResponse(
                success=False,
                filename=file.filename,
                error="Could not extract text from file"
            )
    
    except Exception as e:
        logger.error(f"Error in extract-text endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/learn", response_model=IngestResponse)
async def learn(text: str = Form(...), metadata: Optional[str] = Form(None)):
    """
    Ingest raw text into the knowledge base.
    
    Args:
        text: Text content to ingest
        metadata: Optional JSON metadata
    
    Returns:
        Ingestion result
    """
    try:
        import json
        meta = json.loads(metadata) if metadata else None
        
        result = knowledge_base.ingest_text(text, metadata=meta)
        
        return IngestResponse(
            success=result['success'],
            doc_id=result.get('doc_id'),
            chunks=result.get('chunks')
        )
    
    except Exception as e:
        logger.error(f"Error in ingest text endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search")
async def search_knowledge_base(request: SearchRequest):
    """
    Search the knowledge base.
    
    Args:
        request: Search request with query and top_k
    
    Returns:
        Search results
    """
    try:
        results = knowledge_base.search(request.query, top_k=request.top_k)
        return {
            "success": True,
            "query": request.query,
            "results": results
        }
    
    except Exception as e:
        logger.error(f"Error in search endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ocr")
async def extract_text_from_image(file: UploadFile = File(...)):
    """
    Extract text from an image using OCR.
    
    Args:
        file: Image file
    
    Returns:
        Extracted text and metadata
    """
    try:
        logger.info(f"OCR request for: {file.filename}")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        
        # Extract text
        result = ocr_service.extract_text(tmp_path, return_boxes=True)
        
        # Clean up
        Path(tmp_path).unlink()
        
        return OCRResponse(
            success=True,
            text=result.get("text", ""),
            segments=result.get("segments", []),
            confidence=result.get("confidence", 0.0)
        )
    
    except Exception as e:
        logger.error(f"Error in OCR endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a persistent file for tool usage.
    
    Args:
        file: File to upload
        
    Returns:
        File path and metadata
    """
    try:
        UPLOAD_DIR = Path("uploads")
        UPLOAD_DIR.mkdir(exist_ok=True)
        
        # Create unique filename
        safe_name = f"{uuid.uuid4()}_{file.filename}"
        file_path = UPLOAD_DIR / safe_name
        
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
            
        logger.info(f"File uploaded to: {file_path}")
        
        return {
            "success": True,
            "filename": file.filename,
            "saved_filename": safe_name,
            "file_path": str(file_path.absolute())
        }
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
        Path(tmp_path).unlink()
        
        # Check for errors
        if 'error' in result:
            return {
                "success": False,
                "text": "",
                "segments": [],
                "confidence": 0.0,
                "error": result['error']
            }
        
        return {
            "success": True,
            "text": result.get('text', ''),
            "segments": result.get('segments', []),
            "confidence": result.get('average_confidence', 0.0)
        }
    
    except Exception as e:
        logger.error(f"Error in OCR endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/vision/classify")
async def classify_image(file: UploadFile = File(...), top_k: int = 5):
    """
    Classify an image.
    
    Args:
        file: Image file
        top_k: Number of top predictions to return
    
    Returns:
        Classification results
    """
    try:
        logger.info(f"Vision classification for: {file.filename}")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        
        # Classify
        predictions = vision_service.classify(tmp_path, top_k=top_k)
        
        # Clean up
        Path(tmp_path).unlink()
        
        return {
            "success": True,
            "predictions": predictions
        }
    
    except Exception as e:
        logger.error(f"Error in vision endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/vision/describe")
async def describe_image(
    file: UploadFile = File(...),
    prompt: str = Form(default="Describe what you see in this image in detail.")
):
    """
    Describe an image using vision-language model (InternVL2).
    
    This endpoint uses a multimodal VLM to understand and describe
    image content in natural language.
    
    Args:
        file: Image file (JPEG, PNG, etc.)
        prompt: Optional prompt to guide the description
    
    Returns:
        Natural language description of the image
    """
    try:
        logger.info(f"Vision describe request for: {file.filename}")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        
        # Get description from vision model
        result = orchestrator.runtime.infer_vision(
            image_path=tmp_path,
            prompt=prompt,
            max_tokens=512
        )
        
        # Clean up
        Path(tmp_path).unlink()
        
        if 'error' in result and result['error']:
            return {
                "success": False,
                "description": "",
                "error": result['error']
            }
        
        return {
            "success": True,
            "description": result.get('text', ''),
            "inference_time": result.get('inference_time'),
            "total_time": result.get('total_time')
        }
    
    except Exception as e:
        logger.error(f"Error in vision describe endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    try:
        kb_stats = knowledge_base.get_stats()
        
        return {
            "knowledge_base": kb_stats,
            "services": {
                "orchestrator": "ready",
                "ocr": "ready",
                "vision": "ready"
            }
        }
    
    except Exception as e:
        logger.error(f"Error in stats endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/clear-kb")
async def clear_knowledge_base():
    """Clear all documents from the knowledge base."""
    try:
        # Clear the vector store
        knowledge_base.vector_store.clear()
        knowledge_base.vector_store.save()
        
        logger.info("Knowledge base cleared successfully")
        
        return {
            "success": True,
            "message": "Knowledge base cleared successfully"
        }
    
    except Exception as e:
        logger.error(f"Error clearing knowledge base: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a specific document from the knowledge base."""
    try:
        deleted_count = knowledge_base.vector_store.delete_by_id([doc_id])
        
        if deleted_count > 0:
            logger.info(f"Deleted document {doc_id} ({deleted_count} chunks)")
            return {
                "success": True,
                "doc_id": doc_id,
                "chunks_deleted": deleted_count
            }
        else:
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def list_documents():
    """List all documents in the knowledge base."""
    try:
        documents = knowledge_base.vector_store.get_documents()
        
        return {
            "success": True,
            "documents": documents,
            "total": len(documents)
        }
    
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tools")
async def list_tools():
    """List all available MCP tools."""
    try:
        tools = orchestrator.mcp_server.list_tools()
        
        return {
            "success": True,
            "tools": tools
        }
    
    except Exception as e:
        logger.error(f"Error in tools endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/mcp/resource")
async def get_resource(uri: str):
    """
    Get a resource content by URI from registered handlers.
    
    Args:
        uri: Resource URI (e.g. optician://tryon/file.jpg)
        
    Returns:
        Resource content with appropriate content type
    """
    try:
        content, mime_type = orchestrator.mcp_server.read_resource(uri)
        return Response(content=content, media_type=mime_type)
    except Exception as e:
        logger.error(f"Error serving resource {uri}: {e}")
        if "No handler" in str(e) or "not found" in str(e).lower():
            raise HTTPException(status_code=404, detail=str(e))
        raise HTTPException(status_code=500, detail=str(e))


class ReadFileRequest(BaseModel):
    file_path: str


@app.post("/read")
async def read_file(request: ReadFileRequest):
    """
    Read file contents.
    
    Args:
        request: Request with file_path
    
    Returns:
        File contents
    """
    try:
        result = orchestrator.mcp_server.call_tool('read_file', path=request.file_path)
        
        return {
            "success": True,
            "file_path": request.file_path,
            "content": result
        }
    
    except Exception as e:
        logger.error(f"Error in read endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class ListDirectoryRequest(BaseModel):
    directory_path: str = "."


@app.post("/list")
async def list_directory(request: ListDirectoryRequest):
    """
    List directory contents.
    
    Args:
        request: Request with directory_path
    
    Returns:
        Directory contents
    """
    try:
        result = orchestrator.mcp_server.call_tool('list_directory', path=request.directory_path)
        
        return {
            "success": True,
            "directory_path": request.directory_path,
            "items": result
        }
    
    except Exception as e:
        logger.error(f"Error in list endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------------------------------------------
# Optician Plugin Endpoints
# -----------------------------------------------------------------------------

TRYON_OUTPUT_DIR = Path("mcp_server/optician/data/tryon_output")

@app.get("/optician/tryon/{image_name}")
async def serve_tryon_image(image_name: str):
    """
    Serve generated virtual try-on images.
    
    Args:
        image_name: Name of the image file
    """
    image_path = TRYON_OUTPUT_DIR / image_name
    
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
        
    return FileResponse(image_path, media_type="image/jpeg")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host=api_config['host'],
        port=api_config['port'],
        reload=False
    )
