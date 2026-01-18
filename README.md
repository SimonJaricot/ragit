# 📚 Ragit

A lightweight, local-first Command Line Interface (CLI) for managing a persistent **Retrieval-Augmented Generation** (RAG) system. Ingest your documents and query them entirely offline using Ollama.  
You can also use cloud models from Ollama.  

---

## 🛠️ Tech Stack

* **Language:** Python 3.12+
* **Orchestration:** [LangChain](https://www.langchain.com/)
* **Vector Database:** [ChromaDB](https://www.trychroma.com/)
* **Inference:** [Ollama](https://ollama.com/)
* **Tooling:** `uv` (Package Management), `ruff` (Linting & Formatting)

---

## 🚀 Getting Started

### 1. Prerequisites

Ensure [Ollama](https://ollama.com/) is installed and running. Download the models you want to use:

```bash
ollama pull nomic-embed-text:137m-v1.5-fp16  # recommended
ollama pull deepseek-r1:32b
```

### 2. Installation

Install dependencies using `uv`:

```bash
uv sync
```

### 3. Configuration

Create a `.env` file in the project root with the following variables:

```env
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=nomic-embed-text:137m-v1.5-fp16
LLM_MODEL=deepseek-r1:32b
PERSIST_DIRECTORY=./.chroma_db
```

---

## 📁 Project Structure

```
.
├── ragit/
│   ├── __init__.py
│   ├── cli.py           # Command definitions
│   ├── core.py          # LangChain RAG logic
│   └── store.py         # ChromaDB setup
├── .env                 # Local environment variables
├── pyproject.toml       # UV project definition
└── README.md
```

---

## 💻 Usage

### Quick Start

Get started with Ragit in three simple steps:

```bash
# 1. Add documents to the default collection
uv run ragit add ./docs

# 2. Ask questions about your documents
uv run ragit ask "your question"

# 3. View all collections
uv run ragit list

# Or start interactive mode
uv run ragit
```

### Collection Management

Ragit organizes documents into collections for better organization:

```bash
# Create a new collection
uv run ragit create work-docs

# Add documents to a specific collection
uv run ragit add ./sources --collection work-docs

# Switch default collection
uv run ragit switch work-docs

# List all collections
uv run ragit list

# Show documents in a collection
uv run ragit show

# View collection statistics
uv run ragit stats

# Remove documents or entire collections
uv run ragit remove filename.md
uv run ragit remove --collection old-docs
```

**Supported file types:** `.md` (Markdown), `.txt` (Plain text)

### Add Documents to the RAG System

Add an entire directory:
```bash
uv run ragit add ./sources
```

Add a single file:
```bash
uv run ragit add ./sources/pointers.md
```

Add documents to a specific collection:
```bash
uv run ragit add ./sources --collection my-docs
```

### Query Your Documents

**One-shot query mode:**
```bash
uv run ragit ask "tell me how pointers work"
```

**Query with custom number of results:**
```bash
uv run ragit ask "explain memory allocation" --results 10
```

**Query a specific collection:**
```bash
uv run ragit ask "your question" --collection my-docs
```

**Interactive REPL mode:**
```bash
uv run ragit
> tell me how malloc works
> what causes memory leaks?
> exit
```

### Display Help

```bash
# General help
uv run ragit --help

# Command-specific help
uv run ragit add --help
uv run ragit ask --help
```

---

## 🧪 Development

### Running Tests

```bash
# Run all tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=ragit --cov-report=html

# Run integration tests only
uv run pytest tests/test_integration.py

# Run specific test
uv run pytest tests/test_core.py::test_query_documents
```

### Code Quality

```bash
# Format code
uv run ruff format .

# Lint code
uv run ruff check .

# Auto-fix linting issues
uv run ruff check --fix .

# Type checking
uv run mypy ragit/
```

---

## 🔧 Configuration Options

All configuration is done via environment variables (`.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `EMBEDDING_MODEL` | `nomic-embed-text:137m-v1.5-fp16` | Model for generating embeddings |
| `LLM_MODEL` | `deepseek-r1:32b` | Model for generating responses |
| `PERSIST_DIRECTORY` | `./.chroma_db` | ChromaDB storage location |
| `COLLECTION_NAME` | `default` | Default collection name |

---

## 🐛 Troubleshooting

### "Connection refused" errors

**Problem:** Cannot connect to Ollama
```
ConnectionError: Cannot connect to Ollama at http://localhost:11434
```

**Solution:** Ensure Ollama is running:
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama if not running
ollama serve
```

### "Model not found" errors

**Problem:** Required models are not downloaded
```
Error: model 'nomic-embed-text:137m-v1.5-fp16' not found
```

**Solution:** Download the required models:
```bash
ollama pull nomic-embed-text:137m-v1.5-fp16
ollama pull deepseek-r1:32b
```

### Empty query results

**Problem:** No relevant documents found for query

**Solution:**
1. Verify documents were ingested: Check `.chroma_db/` directory exists
2. Try adding more documents: `uv run ragit add ./more-sources`
3. Increase retrieval results: `uv run ragit ask "question" --results 10`
4. Check if question relates to ingested content

### ChromaDB persistence issues

**Problem:** Documents lost after restart

**Solution:**
1. Ensure `PERSIST_DIRECTORY` is set correctly in `.env`
2. Check permissions on `.chroma_db/` directory
3. Verify ChromaDB files exist: `ls -la .chroma_db/`

---

## 📝 License

This project is open source and available under the [GNU General Public License v3.0 (GPL-3.0)](LICENSE).
