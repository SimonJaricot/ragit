# 🗺️ Ragit Roadmap

This document outlines implemented features and planned enhancements for Ragit.

---

## ✅ Implemented Features

### 📝 Document Management

- **Document Ingestion**
  - Support for Markdown (.md) and plain text (.txt) files
  - Single file or directory ingestion
  - Recursive directory traversal
  - Automatic file discovery and filtering
  - UTF-8 encoding with error handling
  - File metadata extraction (filename, path, type, timestamp)

- **Text Processing**
  - Fixed-size text chunking (1000 characters default)
  - Configurable chunk overlap (200 characters default)
  - Metadata preservation through chunking
  - Chunk preview generation for debugging
  - Edge case handling (empty files, small files)

### 🔍 Query & Retrieval

- **RAG Pipeline**
  - LangChain-based retrieval system
  - Vector similarity search with ChromaDB
  - Ollama LLM integration (deepseek-r1:32b default)
  - Context-aware response generation
  - Clean responses without citations
  - Configurable retrieval size (k parameter, 1-20 chunks)

- **Query Modes**
  - One-shot query mode (`ask` command)
  - Interactive REPL mode
  - Collection-specific queries
  - Custom result count per query

### 💾 Storage & Persistence

- **Vector Store**
  - ChromaDB backend
  - Persistent local storage
  - Collection management (create, get, delete)
  - Document count statistics
  - Efficient embedding storage and retrieval

- **Embeddings**
  - Ollama embeddings (nomic-embed-text:137m-v1.5-fp16)
  - Batch processing for efficiency
  - Local-first operation (no cloud dependencies)

### 🖥️ Command-Line Interface

- **Commands**
  - `ragit add <path>` - Add documents to the system
  - `ragit ask "<question>"` - Query your documents
  - `ragit --version` - Show version information
  - `ragit --help` - Display help information

- **Command Options**
  - `--collection` / `-c` - Specify collection name
  - `--results` / `-k` - Number of chunks to retrieve (1-20)
  - Interactive mode (no command) - REPL interface

- **User Experience**
  - Rich console output with colors and formatting
  - Progress indicators during operations
  - Clear error messages with solutions
  - Markdown rendering for responses
  - Summary statistics after operations

### ⚙️ Configuration

- **Environment Variables**
  - `OLLAMA_BASE_URL` - Ollama API endpoint
  - `EMBEDDING_MODEL` - Embedding model name
  - `LLM_MODEL` - LLM model name
  - `PERSIST_DIRECTORY` - ChromaDB storage location
  - `COLLECTION_NAME` - Default collection name

- **Defaults**
  - Sensible defaults for all configuration
  - `.env.example` template provided
  - Configuration validation at startup

### 🧪 Testing & Quality

- **Test Coverage**
  - 82 unit and integration tests
  - 85% overall code coverage
  - Mock-based unit tests for isolation
  - Real integration tests with ChromaDB
  - Edge case and error handling tests

- **Code Quality**
  - Ruff formatting and linting
  - Type hints with mypy checking
  - Comprehensive error handling
  - Structured logging (INFO, DEBUG, ERROR)
  - Clear code documentation

### 📚 Documentation

- **User Documentation**
  - Comprehensive README with examples
  - Installation and setup guide
  - Usage examples for all commands
  - Troubleshooting section
  - Configuration reference table

- **Developer Documentation**
  - AGENTS.md with development guidelines
  - Code style guidelines
  - Testing guidelines
  - Architecture documentation

---

## 🔮 Planned Features

### 📄 Document Formats

- [ ] **PDF Support**
  - Text extraction from PDF files
  - Handle multi-page documents
  - Preserve formatting and structure
  - Support for both text and scanned PDFs (OCR)

- [ ] **Microsoft Office Documents**
  - DOCX (Word documents)
  - XLSX (Excel spreadsheets)
  - PPTX (PowerPoint presentations)

- [ ] **Web Content**
  - HTML file ingestion
  - Web scraping support
  - URL-based document ingestion
  - Markdown conversion from HTML

- [ ] **Code Files**
  - Programming language support (.py, .js, .java, etc.)
  - Syntax-aware chunking
  - Code comment extraction
  - Function/class-level indexing

- [ ] **Other Formats**
  - CSV and JSON data files
  - LaTeX documents
  - reStructuredText (.rst)
  - AsciiDoc files

### 🧠 Advanced RAG Features

- [ ] **Semantic Chunking**
  - Sentence-based splitting
  - Paragraph-aware chunking
  - Context-preserving splits
  - Adaptive chunk sizes

- [ ] **Hybrid Search**
  - Combine vector and keyword search
  - BM25 integration
  - Weighted fusion strategies
  - Reranking with cross-encoders

- [ ] **Query Enhancement**
  - Query expansion with synonyms
  - Multi-query generation
  - Query reformulation
  - Intent detection

- [ ] **Response Improvements**
  - Streaming responses in real-time
  - Response confidence scores
  - Source attribution (optional)
  - Answer verification

### 🗂️ Collection Management

- [ ] **Collection Operations**
  - `ragit list` - List all collections
  - `ragit switch <collection>` - Switch active collection
  - `ragit collections` - Show all collections with stats
  - `ragit rename <old> <new>` - Rename a collection

- [ ] **Document Management**
  - `ragit docs` - List all ingested documents
  - `ragit remove <path>` - Remove specific documents
  - `ragit update <path>` - Update existing documents
  - `ragit clear` - Clear all documents from collection

- [ ] **Statistics & Info**
  - `ragit stats` - Show detailed system statistics
  - `ragit info <doc>` - Show document information
  - Collection size and document counts
  - Storage usage information

### 🔧 System Features

- [ ] **Import/Export**
  - Export collection to backup file
  - Import from backup
  - Collection migration tools
  - Cross-system portability

- [ ] **Batch Processing**
  - Parallel document ingestion
  - Progress tracking for large batches
  - Resume interrupted ingestion
  - Scheduled updates

- [ ] **Performance**
  - Async operations for I/O
  - Parallel embedding generation
  - Query caching
  - Optimized chunk retrieval

### 🎨 User Interface

- [ ] **Enhanced REPL**
  - Command history (up/down arrows)
  - Autocomplete for collections
  - Multi-line input support
  - Syntax highlighting

- [ ] **Web Interface**
  - Local web UI for document management
  - Visual query interface
  - Collection browser
  - Settings management

- [ ] **API Server**
  - REST API for programmatic access
  - OpenAPI/Swagger documentation
  - Authentication and rate limiting
  - WebSocket support for streaming

### 🤖 LLM & Model Support

- [ ] **Multiple LLM Backends**
  - OpenAI API support
  - Anthropic Claude support
  - Local model alternatives (LLaMA, Mistral)
  - Model switching per query

- [ ] **Advanced Features**
  - Conversation memory/history
  - Follow-up question handling
  - Context window management
  - Custom system prompts

### 🔍 Advanced Querying

- [ ] **Metadata Filtering**
  - Filter by document type
  - Date range queries
  - Custom metadata filters
  - Tag-based filtering

- [ ] **Query History**
  - Save query history
  - Rerun previous queries
  - Export query results
  - Query templates

- [ ] **Advanced Search**
  - Boolean operators (AND, OR, NOT)
  - Phrase matching
  - Fuzzy search
  - Regex support

### 📦 Distribution & Deployment

- [ ] **Docker Support**
  - Dockerfile for easy deployment
  - Docker Compose for full stack
  - Volume management for persistence
  - Multi-architecture builds

- [ ] **Installation**
  - PyPI package publication
  - Homebrew formula
  - APT/RPM packages
  - Windows installer

- [ ] **Cloud Deployment**
  - AWS deployment guide
  - GCP deployment guide
  - Azure deployment guide
  - Self-hosted solutions

### 🔐 Security & Privacy

- [ ] **Access Control**
  - User authentication
  - Collection-level permissions
  - API key management
  - Audit logging

- [ ] **Data Privacy**
  - Encryption at rest
  - Secure model connections
  - PII detection and masking
  - GDPR compliance tools

### 🔌 Integrations

- [ ] **External Sources**
  - Google Drive integration
  - Dropbox integration
  - GitHub repository ingestion
  - Notion database import

- [ ] **Developer Tools**
  - VS Code extension
  - JetBrains plugin
  - Browser extension
  - Slack/Discord bots

- [ ] **APIs & Webhooks**
  - Webhook support for events
  - Custom plugin system
  - Third-party integrations
  - Export to other formats

---

## 📊 Current Statistics

- **Version:** 0.1.0
- **Total Lines of Code:** 354 (excluding tests)
- **Test Coverage:** 85% overall
  - `ragit/core.py`: 98%
  - `ragit/store.py`: 90%
  - `ragit/cli.py`: 67%
  - `ragit/__init__.py`: 100%
- **Total Tests:** 82 (all passing)
- **Dependencies:** Minimal and well-maintained
- **Python Version:** 3.12+

---

## 🎯 Development Principles

- **Simplicity First:** Focus on core functionality before adding features
- **Local-First:** All operations work offline after initial setup
- **Privacy:** No cloud dependencies, all data stays local
- **Performance:** Fast operations with efficient algorithms
- **Testing:** Maintain >80% code coverage
- **Documentation:** Keep docs up-to-date with examples
- **User Experience:** Clear error messages and helpful feedback

---

## 🤝 Contributing

Interested in contributing? Check out:
- Open issues on GitHub
- Feature requests in discussions
- Development guidelines in AGENTS.md
- Code style in project configuration

---

## 📝 Notes

This roadmap is a living document and will be updated as features are implemented and new requirements emerge. Features are organized by priority and feasibility, but the order may change based on user feedback and community needs.
