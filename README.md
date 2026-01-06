# 🧠 Home Modular Neuro-Symbolic AI System

A complete, locally-runnable modular AI system with specialist models, knowledge base, and training capabilities. Optimized for modern hardware including Apple Silicon (MPS), NVIDIA CUDA, and Intel ARC.

## ✨ Features

- **🎯 Intelligent Orchestrator**: Routes requests to specialist adapters using reasoning-based selection (Qwen 2.5 0.5B)
- **🔧 Specialist Models & Adapters**: Efficiently managed via `configs/adapters.yaml`
  - Main Conversation (Qwen 2.5 1.5B)
  - Code Generation (Qwen 2.5 Coder 1.5B)
  - Math & Reasoning (Qwen 2.5 1.5B Specialist)
  - Vision (InternVL2.5-4B & MobileNetV3)
  - OCR (EasyOCR & PaddleOCR)
- **📚 Knowledge Base**: FAISS vector store with automated RAG (PDF, DOCX, MD, images, text)
- **🔌 MCP Server**: Plugin system with tools for files, HTTP, DB, and **Symboliq Optician** (Face Analysis & Try-On)
- **🌐 REST API**: FastAPI-based API for all services
- **💻 CLI Interface**: Interactive console with Rich UI and step-by-step reasoning
- **🖥️ Web Frontend**: Modern React/TypeScript UI with dark/light themes and real-time status
- **🎓 Training System**: LoRA fine-tuning capabilities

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

3. **Download models**
Models are configured in `configs/runtime.yaml` and will be downloaded automatically on first use.

### Usage

#### 1. REST API

Start the API server:
```bash
python api/main.py
```

The API will be available at `http://localhost:8000`.

**Example requests:**

```bash
# Chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Summarize the benefits of renewable energy"}'

# Ingest document
curl -X POST http://localhost:8000/ingest \
  -F "file=@document.pdf"

# Learn text (Memory)
curl -X POST http://localhost:8000/learn \
  -F "text=The sky is blue because of Rayleigh scattering."

# Search Knowledge Base
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Why is the sky blue?", "top_k": 3}'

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
- `/think <query>` - Run a query with visible step-by-step reasoning
- `/learn <text>` - Teach the AI a new fact (saves to long-term memory)
- `/ingest <file>` - Ingest document
- `/ingest-dir <directory>` - Ingest all documents from a directory
- `/search <query>` - Search knowledge base
- `/read <file_path>` - Read and display file contents
- `/list [directory]` - List directory contents
- `/tools` - List all available MCP tools
- `/stats` - Show statistics
- `/clear` - Clear conversation history
- `/exit` - Exit console

**Example usage:**
```
You: Summarize this article about AI...
You: Write a Python function to calculate fibonacci numbers
You: /think Explain how neural networks work
You: /learn The capital of Mars is Utopia Planitia (fictional).
You: /search What is the capital of Mars?
You: /ingest documents/manual.pdf
```

#### 3. Web Frontend

The web frontend provides a modern, visual interface for interacting with the AI system.

**Prerequisites:**
- Node.js 18+ and npm

**Setup and Run:**
```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

The frontend will be available at `http://localhost:5173` (make sure the API is running on port 8000).

**Frontend Features:**
- 💬 **Chat Interface**: Clean, responsive chat with markdown rendering
- 🎨 **Theme Support**: Dark and light mode toggle
- 💭 **Thinking Mode**: Toggle to show AI reasoning process
- 💻 **Code Mode**: Specialized mode for code generation tasks
- 📊 **Database Panel**: Manage knowledge base documents (view, upload, delete)
- ⚙️ **Settings Panel**: Configure frontend preferences
- 🟢 **Live Status**: Real-time orchestrator connection status
- 🌿 **Eco Indicator**: Shows model size with color-coded efficiency (green <3B, orange 3-6B, red >6B)
- 🔒 **Privacy Badge**: Confirms local/sovereign data processing

## 📋 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     User Interface Layer                     │
│               (REST API / CLI Console / Web UI)              │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│               Orchestrator (Adapter Manager)                 │
│            (Qwen 0.5B Reasoning-based Router)                │
└─────┬──────────┬──────────┬──────────┬──────────┬──────────┘
      │          │          │          │          │
┌─────▼────┐ ┌──▼───┐ ┌────▼────┐ ┌──▼───┐ ┌───▼────┐
│Main Chat │ │ Code │ │ Math    │ │ Vision │ │ Optician │
│(Qwen 1.5)│ │(Coder)││(Qwen 1.5)│ │(VLM 4B)│ │ (Tools)  │
└──────────┘ └──────┘ └─────────┘ └──────┘ └────────┘
      │          │          │          │          │
┌─────▼──────────▼──────────▼──────────▼──────────▼──────────┐
│                    Knowledge Base (FAISS)                    │
│              Document Ingestion & RAG Retrieval               │
└──────────────────────────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                      MCP Server (Tools)                      │
│        File | HTTP | DB | Time | Optician (Face/TryOn)       │
└──────────────────────────────────────────────────────────────┘
```

## 🔧 Configuration

Configuration is split into:
- **`configs/system.yaml`**: API settings, logging
- **`configs/runtime.yaml`**: Hardware settings, memory limits, routing rules
- **`configs/adapters.yaml`**: **Single source of truth for all models** (router, specialists, adapters)
- **`configs/orchestration_rules.yaml`**: Routing rules configuration

**To add a new model/adapter:** Just edit `configs/adapters.yaml` - no need to touch other files!

## 📚 Knowledge Base

### Ingest Documents

**Via API:**
```bash
curl -X POST http://localhost:8000/ingest -F "file=@document.pdf"
```

**Via CLI:**
```
/ingest path/to/document.pdf
/ingest-dir path/to/documents/
```

**Via Python:**
```python
from knowledge_base.ingest import DocumentIngestion

kb = DocumentIngestion()
result = kb.ingest_file("document.pdf")
print(f"Ingested {result['chunks']} chunks")
```

## 🔌 MCP Server & Tools

The MCP (Model Context Protocol) server provides tools that the orchestrator can use. Use the CLI command `/tools` to see what is currently available.

## 📊 Model Details

| Model | Purpose | Size | Device Support |
|-------|---------|------|----------------|
| Qwen/Qwen2.5-0.5B-Instruct | Router & Fallback | 0.5B | MPS/CUDA/CPU |
| Qwen/Qwen2.5-1.5B-Instruct | Main Conversation | 1.5B | MPS/CUDA/CPU |
| Qwen/Qwen2.5-Coder-1.5B | Code Generation | 1.5B | MPS/CUDA/CPU |
| InternVL2.5-4B | Image Understanding| 4.0B | MPS/CUDA/CPU |
| BGE-small-en | Embeddings | 100M | MPS/CUDA/CPU |
| EasyOCR / PaddleOCR | OCR | Tiny | GPU/CPU |
| MobileNetV3-small | Vision Classification | 2.5M | MPS/CUDA/CPU |

## 🛠️ Development

### Project Structure

```
neuro_symbolic_ai/
├── api/                    # REST API
│   └── main.py
├── cli/                    # CLI console
│   └── console.py
├── frontend/               # Web Frontend (React + TypeScript)
│   ├── src/
│   │   ├── components/     # UI components (Chat, Dashboard, Settings)
│   │   ├── services/       # API client services
│   │   └── contexts/       # React contexts (Theme)
│   ├── package.json
│   └── vite.config.ts
├── orchestrator/           # Orchestrator logic
│   ├── orchestrator_service.py
│   └── prompts/
├── model_services/         # Specialist models
│   ├── summarizer_service.py
│   ├── code_service.py
│   ├── ocr_service.py
│   └── vision_service.py
├── knowledge_base/         # Vector store & ingestion
│   ├── ingest.py
│   └── vectorstore.py
├── mcp_server/            # MCP server & tools
│   ├── server.py
│   └── tools/
├── models/                # Model storage
├── training/              # Training scripts
│   ├── finetune_orchestrator.py
│   └── datasets/
├── utils/                 # Utilities
└── configs/               # Configuration files
    ├── system.yaml
    ├── runtime.yaml
    └── orchestration_rules.yaml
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

- Qwen Team for the excellent 2.5 models
- Hugging Face for model hosting
- PaddlePaddle for PaddleOCR
- Google for MobileNet
