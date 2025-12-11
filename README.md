# 🧠 Home Modular Neuro-Symbolic AI System

A complete, locally-runnable modular AI system with specialist models, knowledge base, and training capabilities. Optimized for Apple Silicon (MPS) but works on CUDA and CPU as well.

## ✨ Features

- **🎯 Intelligent Orchestrator**: Routes requests to specialist models using LLM-based routing
- **🔧 Specialist Models**:
  - Summarization (Phi-1.5)
  - Code Generation (StarCoder2-3B)
  - Mathematical Reasoning (Phi-1.5)
  - Information Extraction (Flan-T5-small)
  - OCR (PaddleOCR)
  - Vision Classification (MobileNetV3)
- **📚 Knowledge Base**: FAISS vector store with document ingestion (PDF, DOCX, MD, images, text)
- **🔌 MCP Server**: Plugin system for custom tools (file, HTTP, database operations)
- **🌐 REST API**: FastAPI-based API for all services
- **💻 CLI Interface**: Interactive console with Rich UI
- **🎓 Training System**: LoRA fine-tuning for all models

## 🚀 Quick Start

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd neuro_symbolic_ai
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download models** (first run will download automatically)

### Usage

#### 1. REST API

Start the API server:
```bash
python api/main.py
```

The API will be available at `http://localhost:8000`

**Example requests:**

```bash
# Chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Summarize the benefits of renewable energy"}'

# Ingest document
curl -X POST http://localhost:8000/ingest \
  -F "file=@document.pdf"

# OCR
curl -X POST http://localhost:8000/ocr \
  -F "file=@image.png"

# Vision classification
curl -X POST http://localhost:8000/vision/classify?top_k=3 \
  -F "file=@photo.jpg"
```

#### 2. CLI Console

Run the interactive console:
```bash
python cli/console.py
```

**Available commands:**
- `/help` - Show help
- `/ingest <file>` - Ingest document
- `/search <query>` - Search knowledge base
- `/stats` - Show statistics
- `/exit` - Exit console

**Example usage:**
```
You: Summarize this article about AI...
You: Write a Python function to calculate fibonacci numbers
You: Solve: 2x + 5 = 13
You: /ingest documents/manual.pdf
You: What does the manual say about installation?
```

## 📋 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     User Interface Layer                     │
│                  (REST API / CLI Console)                    │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                   Orchestrator (LLM Router)                  │
│          Routes requests to specialist models/tools          │
└─────┬──────────┬──────────┬──────────┬──────────┬──────────┘
      │          │          │          │          │
┌─────▼────┐ ┌──▼───┐ ┌────▼────┐ ┌──▼───┐ ┌───▼────┐
│Summarizer│ │ Code │ │  Math   │ │ OCR  │ │ Vision │
└──────────┘ └──────┘ └─────────┘ └──────┘ └────────┘
      │          │          │          │          │
┌─────▼──────────▼──────────▼──────────▼──────────▼──────────┐
│                    Knowledge Base (FAISS)                    │
│              Document Ingestion & Retrieval                  │
└──────────────────────────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                      MCP Server (Tools)                      │
│           File Tools | HTTP Tools | DB Tools                │
└──────────────────────────────────────────────────────────────┘
```

## 🔧 Configuration

Configuration is split into:
- **`configs/system.yaml`**: API settings, logging
- **`configs/runtime.yaml`**: Model paths, memory limits, devices
- **`configs/adapters.yaml`**: Adapter definitions

Edit `configs/runtime.yaml` to change models or enable low-memory mode.

## 📚 Knowledge Base

### Ingest Documents

**Via API:**
```bash
curl -X POST http://localhost:8000/ingest -F "file=@document.pdf"
```

**Via CLI:**
```
/ingest path/to/document.pdf
```

**Via Python:**
```python
from knowledge_base.ingest import DocumentIngestion

kb = DocumentIngestion()
result = kb.ingest_file("document.pdf")
print(f"Ingested {result['chunks']} chunks")
```

### Search Knowledge Base

```python
from knowledge_base.ingest import DocumentIngestion

kb = DocumentIngestion()
results = kb.search("What is machine learning?", top_k=5)

for result in results:
    print(f"Score: {result['score']:.3f}")
    print(f"Text: {result['text'][:200]}...")
```

## 🎓 Training

### Fine-tune Models with LoRA

**Example: Fine-tune the orchestrator**

```bash
python training/finetune_orchestrator.py \
  --data training/datasets/orchestrator.jsonl \
  --epochs 3 \
  --batch_size 4 \
  --output models/orchestrator_finetuned
```

**Dataset format (JSONL):**
```jsonl
{"instruction": "Route this request", "input": "Summarize this text...", "output": "{\"intent\": \"summarize\", ...}"}
{"instruction": "Route this request", "input": "Write Python code...", "output": "{\"intent\": \"code\", ...}"}
```

### Create Custom Training Data

```python
from training.create_synthetic_data import generate_routing_examples

examples = generate_routing_examples(num_examples=1000)
# Save to JSONL for training
```

## 🔌 MCP Server & Tools

The MCP (Model Context Protocol) server provides tools that the orchestrator can use:

### Available Tools

**File Tools:**
- `read_file(path)` - Read file contents
- `write_file(path, content)` - Write to file
- `list_directory(path)` - List directory contents
- `search_files(directory, pattern)` - Search for files

**HTTP Tools:**
- `http_get(url)` - Make GET request
- `http_post(url, data)` - Make POST request
- `fetch_webpage(url)` - Fetch and parse webpage

**Database Tools:**
- `query_sqlite(db_path, query)` - Execute SQLite query
- `create_sqlite_table(db_path, table_name, schema)` - Create table
- `insert_sqlite_data(db_path, table_name, data)` - Insert data

### Create Custom Tools

```python
from mcp_server.server import mcp_tool

@mcp_tool(name="my_custom_tool")
def my_tool(param1: str, param2: int) -> dict:
    """
    Description of what this tool does.
    
    Args:
        param1: First parameter
        param2: Second parameter
    
    Returns:
        Result dictionary
    """
    # Your tool logic here
    return {"result": "success"}
```

## 📊 Model Details

| Model | Purpose | Size | Device Support |
|-------|---------|------|----------------|
| TinyLlama-1.1B | Orchestrator | 1.1B | MPS/CUDA/CPU |
| MiniLM-L6-v2 | Intent Classification | 22M | MPS/CUDA/CPU |
| BGE-small-en | Embeddings | 100M | MPS/CUDA/CPU |
| Phi-1.5 | Summarization & Math | 1.3B | MPS/CUDA/CPU |
| StarCoder2-3B | Code Generation | 3B | MPS/CUDA/CPU |
| Flan-T5-small | Extraction | 80M | MPS/CUDA/CPU |
| PaddleOCR | OCR | Tiny | CPU |
| MobileNetV3-small | Vision | 2.5M | MPS/CUDA/CPU |

## 🛠️ Development

### Project Structure

```
neuro_symbolic_ai/
├── api/                    # REST API
│   └── main.py
├── cli/                    # CLI console
│   └── console.py
├── orchestrator/           # Orchestrator & routing
│   ├── orchestrator_service.py
│   ├── orchestration_rules.yaml
│   └── prompts/
├── model_services/         # Specialist models
│   ├── summarizer_service.py
│   ├── code_service.py
│   ├── math_service.py
│   ├── extraction_service.py
│   ├── ocr_service.py
│   └── vision_service.py
├── knowledge_base/         # Vector store & ingestion
│   ├── ingest.py
│   └── vectorstore.py
├── mcp_server/            # MCP server & tools
│   ├── server.py
│   └── tools/
├── models/                # Model storage
│   ├── embeddings/
│   └── ...
├── training/              # Training scripts
│   ├── lora_finetune_template.py
│   └── datasets/
├── utils/                 # Utilities
│   ├── logging.py
│   ├── text_utils.py
│   ├── pdf_utils.py
│   └── image_utils.py
└── configs/              # Configuration files
```

### Running Tests

```bash
pytest tests/
```

## 📝 API Documentation

Once the API is running, visit:
- **Interactive docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- Hugging Face for model hosting
- Microsoft for Phi models
- BigCode for StarCoder
- Google for Flan-T5 and MobileNet
- PaddlePaddle for PaddleOCR

## 🐛 Troubleshooting

### Common Issues

**1. MPS not available**
- Ensure you're on macOS with Apple Silicon
- Update to latest PyTorch: `pip install --upgrade torch`

**2. Out of memory**
- Enable low-memory mode in `configs/runtime.yaml`
- Use smaller models
- Enable model offloading

**3. Models not downloading**
- Check internet connection
- Set HuggingFace token if needed: `export HF_TOKEN=your_token`

**4. FAISS index errors**
- Delete `knowledge_base/vectorstore/` and reingest documents
- Check embedding dimensions match

## 📞 Support

For issues and questions:
- Open an issue on GitHub
- Check documentation in `docs/`
- Review example usage in `examples/`

---

**Built with ❤️ for the AI community**
