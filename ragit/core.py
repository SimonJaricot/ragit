"""Core RAG logic and document processing.

This module contains the RAG engine, document loaders, and text processing.
"""

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragit.store import VectorStore

logger = logging.getLogger(__name__)

# Supported file extensions
SUPPORTED_EXTENSIONS = {".md", ".txt"}

# Collection name validation pattern
COLLECTION_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]$")


def get_config_path() -> Path:
    """Get the path to the configuration file.

    Returns:
        Path to config file (project-local first, then user home)
    """
    # Try project-local config first
    local_config = Path.cwd() / ".ragit" / "config.json"
    if local_config.exists():
        return local_config

    # Fall back to user home directory
    home_config = Path.home() / ".ragit" / "config.json"
    return home_config


def read_config() -> dict[str, Any]:
    """Read configuration from file.

    Returns:
        Configuration dictionary, or empty dict if not found
    """
    config_path = get_config_path()

    if not config_path.exists():
        return {}

    try:
        with open(config_path, encoding="utf-8") as f:
            result: dict[str, Any] = json.load(f)
            return result
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Failed to read config file {config_path}: {e}")
        return {}


def write_config(config: dict[str, Any]) -> None:
    """Write configuration to file.

    Args:
        config: Configuration dictionary to write
    """
    config_path = get_config_path()

    # Ensure directory exists
    config_path.parent.mkdir(parents=True, exist_ok=True)

    # Write atomically (temp file + rename)
    temp_path = config_path.with_suffix(".tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        temp_path.rename(config_path)
        logger.info(f"Configuration saved to {config_path}")
    except Exception as e:
        logger.error(f"Failed to write config file: {e}")
        if temp_path.exists():
            temp_path.unlink()
        raise


def get_default_collection() -> str | None:
    """Get the default collection from config.

    Returns:
        Default collection name, or None if not set
    """
    config = read_config()
    return config.get("default_collection")


def set_default_collection(collection_name: str) -> None:
    """Set the default collection in config.

    Args:
        collection_name: Name of collection to set as default
    """
    config = read_config()
    config["default_collection"] = collection_name
    config["last_updated"] = datetime.now().isoformat()
    config["version"] = "1.0"
    write_config(config)


def clear_default_collection() -> None:
    """Clear the default collection from config (if set)."""
    config = read_config()
    if "default_collection" in config:
        del config["default_collection"]
        config["last_updated"] = datetime.now().isoformat()
        write_config(config)


def validate_collection_name(name: str) -> tuple[bool, str]:
    """Validate collection name against ChromaDB requirements.

    Args:
        name: Collection name to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not name:
        return False, "Collection name cannot be empty"

    if len(name) < 3:
        return False, f"Collection name must be at least 3 characters long\nGiven: '{name}'"

    if len(name) > 63:
        truncated = name[:50] + "..."
        return (
            False,
            f"Collection name must be 63 characters or less\nGiven: '{truncated}' ({len(name)} characters)",
        )

    if not name[0].isalnum():
        return (
            False,
            f"Collection name must start with a letter or number\nGiven: '{name}'",
        )

    if not name[-1].isalnum():
        return (
            False,
            f"Collection name must end with a letter or number\nGiven: '{name}'",
        )

    if not COLLECTION_NAME_PATTERN.match(name):
        return (
            False,
            f"Collection name contains invalid characters\nGiven: '{name}'\nValid characters: letters, numbers, dots, underscores, hyphens",
        )

    return True, ""


class DocumentLoader:
    """Document loader for markdown and text files."""

    @staticmethod
    def load_file(file_path: Path) -> Document:
        """Load a single document file.

        Args:
            file_path: Path to the document file

        Returns:
            LangChain Document with content and metadata

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file type is not supported
            UnicodeDecodeError: If file encoding is invalid
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Path is not a file: {file_path}")

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {file_path.suffix}. "
                f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
            )

        logger.debug(f"Loading file: {file_path}")

        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            logger.error(f"Failed to decode file {file_path}: {e}")
            raise

        # Create metadata
        metadata = {
            "source": str(file_path),
            "filename": file_path.name,
            "file_type": file_path.suffix.lower(),
            "timestamp": datetime.now().isoformat(),
        }

        return Document(page_content=content, metadata=metadata)

    @staticmethod
    def discover_files(path: Path) -> list[Path]:
        """Discover all supported document files in a path.

        Args:
            path: File or directory path

        Returns:
            List of discovered file paths

        Raises:
            FileNotFoundError: If path doesn't exist
        """
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        if path.is_file():
            # Single file
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                return [path]
            else:
                logger.warning(f"File {path} has unsupported extension {path.suffix}, skipping")
                return []

        # Directory - recursively find all supported files
        logger.info(f"Scanning directory: {path}")
        files: list[Path] = []
        for ext in SUPPORTED_EXTENSIONS:
            files.extend(path.rglob(f"*{ext}"))

        logger.info(f"Found {len(files)} supported files")
        return sorted(files)

    @staticmethod
    def load_documents(paths: list[Path]) -> list[Document]:
        """Load multiple document files.

        Args:
            paths: List of file paths

        Returns:
            List of LangChain Documents

        Raises:
            ValueError: If no valid documents could be loaded
        """
        documents = []
        errors = []

        for path in paths:
            try:
                doc = DocumentLoader.load_file(path)
                documents.append(doc)
            except Exception as e:
                logger.error(f"Failed to load {path}: {e}")
                errors.append((path, str(e)))

        if not documents and errors:
            raise ValueError(f"Failed to load any documents. Errors: {len(errors)} files failed")

        if errors:
            logger.warning(f"Loaded {len(documents)} documents with {len(errors)} errors")

        return documents


class TextSplitter:
    """Text splitter for chunking documents."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Initialize the text splitter.

        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of overlapping characters between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )
        logger.debug(f"Text splitter initialized: chunk_size={chunk_size}, overlap={chunk_overlap}")

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split documents into chunks with metadata.

        Args:
            documents: List of LangChain Documents

        Returns:
            List of chunked Documents with metadata including chunk previews
        """
        logger.info(f"Splitting {len(documents)} documents into chunks")

        enhanced_chunks = []

        for doc in documents:
            # Split this document into chunks
            doc_chunks = self._splitter.split_documents([doc])

            # Add chunk preview for each chunk
            for chunk in doc_chunks:
                chunk_content = chunk.page_content

                # Add chunk preview for citation (first line of chunk)
                first_line = (
                    chunk_content.split("\n")[0].strip()
                    if chunk_content.strip()
                    else chunk_content[:50]
                )
                chunk.metadata["chunk_preview"] = first_line[:80]  # First 80 chars

                enhanced_chunks.append(chunk)

        logger.info(f"Created {len(enhanced_chunks)} chunks with line number metadata")
        return enhanced_chunks


class RAGEngine:
    """RAG engine for document ingestion and querying."""

    def __init__(
        self,
        vector_store: VectorStore,
        llm_model: str = "deepseek-r1:32b",
        ollama_base_url: str = "http://localhost:11434",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        """Initialize the RAG engine.

        Args:
            vector_store: VectorStore instance for embeddings
            llm_model: Ollama LLM model name
            ollama_base_url: Base URL for Ollama API
            chunk_size: Text chunk size in characters
            chunk_overlap: Overlap between chunks in characters

        Raises:
            ConnectionError: If unable to connect to Ollama
        """
        self.vector_store = vector_store
        self.llm_model = llm_model
        self.ollama_base_url = ollama_base_url

        # Initialize components
        self.loader = DocumentLoader()
        self.splitter = TextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        logger.info(f"Initializing RAG engine with LLM: {llm_model}")

        try:
            # Initialize Ollama LLM
            self.llm = OllamaLLM(
                model=llm_model,
                base_url=ollama_base_url,
                temperature=0.7,
            )
        except Exception as e:
            logger.error(f"Failed to initialize Ollama LLM: {e}")
            raise ConnectionError(f"Failed to initialize Ollama LLM: {e}") from e

        logger.info("RAG engine initialized successfully")

    def add_documents(self, paths: list[Path]) -> dict[str, Any]:
        """Add documents to the RAG system.

        Args:
            paths: List of file or directory paths

        Returns:
            Dictionary with ingestion statistics

        Raises:
            ValueError: If no valid documents found
            RuntimeError: If ingestion fails
        """
        logger.info(f"Starting document ingestion for {len(paths)} path(s)")

        # Discover all files
        all_files = []
        for path in paths:
            discovered = self.loader.discover_files(path)
            all_files.extend(discovered)

        if not all_files:
            raise ValueError("No supported documents found in provided paths")

        logger.info(f"Discovered {len(all_files)} files to process")

        # Load documents
        documents = self.loader.load_documents(all_files)
        logger.info(f"Loaded {len(documents)} documents")

        # Split into chunks
        chunks = self.splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks")

        # Extract texts and metadata for vector store
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # Add to vector store
        try:
            self.vector_store.add_embeddings(texts, metadatas)
            logger.info("Successfully added embeddings to vector store")
        except Exception as e:
            logger.error(f"Failed to add embeddings: {e}")
            raise RuntimeError(f"Failed to add embeddings: {e}") from e

        # Return statistics
        stats = {
            "files_processed": len(all_files),
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "files": [str(f) for f in all_files],
        }

        logger.info(f"Ingestion complete: {stats}")
        return stats

    def query(self, question: str, k: int = 4) -> str:
        """Query the RAG system with cited sources.

        Args:
            question: User's question
            k: Number of relevant chunks to retrieve

        Returns:
            Generated answer with source citations

        Raises:
            ValueError: If question is empty
            RuntimeError: If query fails
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        logger.info(f"Processing query: {question[:100]}...")

        try:
            # Query vector store for relevant context
            results = self.vector_store.query(question, k=k)

            if not results:
                logger.warning("No relevant documents found")
                return "I couldn't find any relevant information to answer your question."

            # Build context from results
            context_parts = []

            for result in results:
                text = result["text"]
                context_parts.append(text)

            context = "\n\n".join(context_parts)

            # Build prompt
            prompt = f"""You are a helpful assistant that answers questions based on provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer the question using ONLY information from the context above
- Provide a clear, concise answer
- If the context doesn't contain enough information, say so clearly

Answer:"""

            # Generate response
            logger.debug("Generating response with LLM")
            response = self.llm.invoke(prompt)

            logger.info("Query completed successfully")
            return response

        except Exception as e:
            logger.error(f"Query failed: {e}")
            raise RuntimeError(f"Query failed: {e}") from e

    def get_stats(self) -> dict[str, Any]:
        """Get RAG system statistics.

        Returns:
            Dictionary containing system statistics
        """
        return {
            "vector_store": self.vector_store.get_collection_stats(),
            "llm_model": self.llm_model,
            "chunk_size": self.splitter.chunk_size,
            "chunk_overlap": self.splitter.chunk_overlap,
        }
