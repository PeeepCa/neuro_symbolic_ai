# 🚀 Getting Started

## Prerequisites

- Python 3.9+
- 8GB+ RAM (16GB recommended)
- 20GB+ free disk space

## Installation

1. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Verify installation**
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
```

## Configuration

### Standard Configuration (16GB+ RAM)

Use the default `config.yaml` for systems with 16GB or more RAM.

### Low-Memory Configuration (8GB RAM)

**For MacBook Pro M2 8GB and similar systems**, use the optimized `config_lowmem.yaml`:

- **Smaller models**: Uses TinyLlama and smaller variants
- **8-bit quantization**: Reduces memory usage by 50-75%
- **CPU device**: Better memory management than MPS on 8GB systems
- **Lazy loading**: Models load on-demand and unload after use
- **Reduced batch sizes**: Optimized for memory constraints

To use the low-memory config:
```bash
python cli/console.py --config config_lowmem.yaml
```

## First Run

### 1. Start the API Server

**Standard systems (16GB+ RAM):**
```bash
python api/main.py
```

**Low-memory systems (8GB RAM):**
```bash
# Option 1: Using environment variable
export AI_CONFIG=config_lowmem.yaml  # On Windows: set AI_CONFIG=config_lowmem.yaml
python api/main.py

# Option 2: Using command-line argument
python api/main.py config_lowmem.yaml
```

The first run will download models automatically. This may take 10-30 minutes depending on your internet connection.

### 2. Test the API

```bash
# Health check
curl http://localhost:8000/health

# Simple chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello! Can you help me?"}'
```

### 3. Try the CLI

**Standard systems (16GB+ RAM):**
```bash
python cli/console.py
```

**Low-memory systems (8GB RAM):**
```bash
python cli/console.py --config config_lowmem.yaml
```

## Quick Examples

### Summarization

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Summarize: Artificial intelligence is transforming industries..."
  }'
```

### Code Generation

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Write a Python function to check if a number is prime"
  }'
```

### Math Problem

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Solve: 2x^2 + 5x - 3 = 0"
  }'
```

### Document Ingestion

```bash
# Ingest a PDF
curl -X POST http://localhost:8000/ingest \
  -F "file=@path/to/document.pdf"

# Search the knowledge base
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the main topic?",
    "top_k": 3
  }'
```

## Next Steps

- Read the [README](README.md) for full documentation
- Explore the [API documentation](http://localhost:8000/docs) (when server is running)
- Check out example scripts in `examples/`
- Learn about [training models](docs/TRAINING.md)

## Troubleshooting

### Models not downloading

If models fail to download, you can manually download them:

```python
from transformers import AutoModel, AutoTokenizer

# Download orchestrator
AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
AutoModel.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Download embeddings
from sentence_transformers import SentenceTransformer
SentenceTransformer("BAAI/bge-small-en-v1.5")
```

### Memory issues

If you encounter out-of-memory errors:

**On 8GB systems (MacBook Pro M2, etc.):**

1. **Use the low-memory configuration:**
   ```bash
   python cli/console.py --config config_lowmem.yaml
   ```

2. **The low-memory config includes:**
   - 8-bit quantized models (50-75% less memory)
   - Lazy loading (only one model in memory at a time)
   - CPU device (better memory management)
   - Smaller model variants

**On systems with 16GB+ RAM:**

1. Edit `config.yaml` and set smaller batch sizes
2. Use CPU instead of MPS/CUDA for some models
3. Close other applications

**Performance expectations:**
- **8GB RAM**: First query may take 10-30 seconds (model loading), subsequent queries 3-10 seconds
- **16GB+ RAM**: Faster startup and inference times

### Import errors

Make sure you're in the project root directory and the virtual environment is activated:

```bash
cd neuro_symbolic_ai
source venv/bin/activate  # or venv\Scripts\activate on Windows
```

## Support

- 📖 [Full Documentation](README.md)
- 🐛 [Report Issues](https://github.com/your-repo/issues)
- 💬 [Discussions](https://github.com/your-repo/discussions)
