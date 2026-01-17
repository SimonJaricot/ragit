"""Tests for core RAG functionality."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from ragit.core import (
    DocumentLoader,
    RAGEngine,
    TextSplitter,
    get_config_path,
    get_default_collection,
    read_config,
    set_default_collection,
    validate_collection_name,
    write_config,
)


class TestDocumentLoader:
    """Tests for DocumentLoader class."""

    def test_load_file_text(self, sample_text_file: Path) -> None:
        """Test loading a text file."""
        doc = DocumentLoader.load_file(sample_text_file)

        assert isinstance(doc, Document)
        assert "sample text file" in doc.page_content
        assert doc.metadata["source"] == str(sample_text_file)
        assert doc.metadata["filename"] == "sample.txt"
        assert doc.metadata["file_type"] == ".txt"
        assert "timestamp" in doc.metadata

    def test_load_file_markdown(self, sample_markdown_file: Path) -> None:
        """Test loading a markdown file."""
        doc = DocumentLoader.load_file(sample_markdown_file)

        assert isinstance(doc, Document)
        assert "Sample Document" in doc.page_content
        assert doc.metadata["file_type"] == ".md"
        assert doc.metadata["filename"] == "sample.md"

    def test_load_file_not_found(self, tmp_path: Path) -> None:
        """Test loading non-existent file."""
        with pytest.raises(FileNotFoundError, match="File not found"):
            DocumentLoader.load_file(tmp_path / "nonexistent.txt")

    def test_load_file_not_a_file(self, tmp_path: Path) -> None:
        """Test loading a directory as file."""
        with pytest.raises(ValueError, match="Path is not a file"):
            DocumentLoader.load_file(tmp_path)

    def test_load_file_unsupported_type(self, tmp_path: Path) -> None:
        """Test loading unsupported file type."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"PDF content")

        with pytest.raises(ValueError, match="Unsupported file type"):
            DocumentLoader.load_file(pdf_file)

    def test_load_file_encoding_error(self, tmp_path: Path) -> None:
        """Test loading file with invalid encoding."""
        bad_file = tmp_path / "bad.txt"
        bad_file.write_bytes(b"\xff\xfe\xfd")

        with pytest.raises(UnicodeDecodeError):
            DocumentLoader.load_file(bad_file)

    def test_discover_files_single_file(self, sample_text_file: Path) -> None:
        """Test discovering a single file."""
        files = DocumentLoader.discover_files(sample_text_file)

        assert len(files) == 1
        assert files[0] == sample_text_file

    def test_discover_files_directory(self, sample_directory: Path) -> None:
        """Test discovering files in a directory."""
        files = DocumentLoader.discover_files(sample_directory)

        assert len(files) == 3
        assert all(f.suffix in {".txt", ".md"} for f in files)

    def test_discover_files_unsupported_file(self, tmp_path: Path) -> None:
        """Test discovering unsupported file returns empty list."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"PDF")

        files = DocumentLoader.discover_files(pdf_file)

        assert len(files) == 0

    def test_discover_files_not_found(self, tmp_path: Path) -> None:
        """Test discovering non-existent path."""
        with pytest.raises(FileNotFoundError, match="Path not found"):
            DocumentLoader.discover_files(tmp_path / "nonexistent")

    def test_load_documents_success(self, sample_directory: Path) -> None:
        """Test loading multiple documents."""
        files = DocumentLoader.discover_files(sample_directory)
        docs = DocumentLoader.load_documents(files)

        assert len(docs) == 3
        assert all(isinstance(doc, Document) for doc in docs)

    def test_load_documents_with_errors(self, tmp_path: Path) -> None:
        """Test loading documents with some failures."""
        good_file = tmp_path / "good.txt"
        good_file.write_text("Good content")

        bad_file = tmp_path / "bad.txt"
        bad_file.write_bytes(b"\xff\xfe\xfd")

        # Should load good file and log error for bad file
        docs = DocumentLoader.load_documents([good_file, bad_file])

        assert len(docs) == 1
        assert docs[0].page_content == "Good content"

    def test_load_documents_all_fail(self, tmp_path: Path) -> None:
        """Test loading documents when all fail."""
        bad_file = tmp_path / "bad.txt"
        bad_file.write_bytes(b"\xff\xfe\xfd")

        with pytest.raises(ValueError, match="Failed to load any documents"):
            DocumentLoader.load_documents([bad_file])


class TestTextSplitter:
    """Tests for TextSplitter class."""

    def test_text_splitter_initialization(self) -> None:
        """Test text splitter initialization."""
        splitter = TextSplitter(chunk_size=500, chunk_overlap=100)

        assert splitter.chunk_size == 500
        assert splitter.chunk_overlap == 100

    def test_text_splitter_default_values(self) -> None:
        """Test text splitter with default values."""
        splitter = TextSplitter()

        assert splitter.chunk_size == 1000
        assert splitter.chunk_overlap == 200

    def test_split_documents_small(self) -> None:
        """Test splitting small documents."""
        splitter = TextSplitter(chunk_size=100, chunk_overlap=20)
        docs = [
            Document(
                page_content="Short document",
                metadata={"source": "test.txt"},
            )
        ]

        chunks = splitter.split_documents(docs)

        assert len(chunks) >= 1
        assert all(isinstance(chunk, Document) for chunk in chunks)
        assert all(chunk.metadata["source"] == "test.txt" for chunk in chunks)

    def test_split_documents_large(self) -> None:
        """Test splitting large documents into multiple chunks."""
        splitter = TextSplitter(chunk_size=50, chunk_overlap=10)
        long_text = "A " * 100  # 200 characters
        docs = [
            Document(
                page_content=long_text,
                metadata={"source": "test.txt"},
            )
        ]

        chunks = splitter.split_documents(docs)

        assert len(chunks) > 1
        assert all(len(chunk.page_content) <= 60 for chunk in chunks)  # Allow some flex

    def test_split_documents_preserves_metadata(self) -> None:
        """Test that splitting preserves metadata."""
        splitter = TextSplitter(chunk_size=50, chunk_overlap=10)
        metadata = {"source": "test.txt", "author": "Test Author"}
        docs = [
            Document(
                page_content="Content " * 20,
                metadata=metadata,
            )
        ]

        chunks = splitter.split_documents(docs)

        for chunk in chunks:
            assert chunk.metadata["source"] == "test.txt"
            assert chunk.metadata["author"] == "Test Author"


class TestRAGEngine:
    """Tests for RAGEngine class."""

    @pytest.fixture
    def mock_vector_store(self) -> Mock:
        """Create mock vector store."""
        store = Mock()
        store.add_embeddings.return_value = None
        store.query.return_value = [
            {
                "text": "Test context",
                "metadata": {"source": "test.txt"},
                "distance": 0.1,
            }
        ]
        store.get_collection_stats.return_value = {
            "document_count": 10,
            "collection_name": "test",
        }
        return store

    @pytest.fixture
    def mock_llm(self) -> Mock:
        """Create mock LLM."""
        llm = Mock()
        llm.invoke.return_value = "This is a test answer."
        return llm

    @pytest.fixture
    def rag_engine(self, mock_vector_store: Mock, mock_llm: Mock) -> RAGEngine:
        """Create RAGEngine with mocked dependencies."""
        with patch("ragit.core.OllamaLLM", return_value=mock_llm):
            engine = RAGEngine(
                vector_store=mock_vector_store,
                llm_model="test-model",
            )
        return engine

    def test_rag_engine_initialization(self, mock_vector_store: Mock, mock_llm: Mock) -> None:
        """Test RAG engine initialization."""
        with patch("ragit.core.OllamaLLM", return_value=mock_llm):
            engine = RAGEngine(
                vector_store=mock_vector_store,
                llm_model="test-model",
                chunk_size=500,
                chunk_overlap=100,
            )

        assert engine.vector_store == mock_vector_store
        assert engine.llm_model == "test-model"
        assert engine.splitter.chunk_size == 500
        assert engine.splitter.chunk_overlap == 100

    def test_add_documents_single_file(self, rag_engine: RAGEngine, sample_text_file: Path) -> None:
        """Test adding a single document."""
        stats = rag_engine.add_documents([sample_text_file])

        assert stats["files_processed"] == 1
        assert stats["documents_loaded"] == 1
        assert stats["chunks_created"] >= 1
        assert str(sample_text_file) in stats["files"]

        rag_engine.vector_store.add_embeddings.assert_called_once()

    def test_add_documents_directory(self, rag_engine: RAGEngine, sample_directory: Path) -> None:
        """Test adding documents from directory."""
        stats = rag_engine.add_documents([sample_directory])

        assert stats["files_processed"] == 3
        assert stats["documents_loaded"] == 3
        assert stats["chunks_created"] >= 3

        rag_engine.vector_store.add_embeddings.assert_called_once()

    def test_add_documents_no_files(self, rag_engine: RAGEngine, tmp_path: Path) -> None:
        """Test adding documents when no valid files found."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        with pytest.raises(ValueError, match="No supported documents found"):
            rag_engine.add_documents([empty_dir])

    def test_add_documents_vector_store_failure(
        self, rag_engine: RAGEngine, sample_text_file: Path
    ) -> None:
        """Test error handling when vector store fails."""
        rag_engine.vector_store.add_embeddings.side_effect = Exception("Store error")

        with pytest.raises(RuntimeError, match="Failed to add embeddings"):
            rag_engine.add_documents([sample_text_file])

    def test_query_success(self, rag_engine: RAGEngine) -> None:
        """Test successful query."""
        response = rag_engine.query("What is this about?")

        # Should contain the answer
        assert "This is a test answer." in response
        rag_engine.vector_store.query.assert_called_once_with("What is this about?", k=4)
        rag_engine.llm.invoke.assert_called_once()

    def test_query_with_custom_k(self, rag_engine: RAGEngine) -> None:
        """Test query with custom k value."""
        response = rag_engine.query("Test question", k=10)

        assert response is not None
        rag_engine.vector_store.query.assert_called_once_with("Test question", k=10)

    def test_query_empty_question(self, rag_engine: RAGEngine) -> None:
        """Test query with empty question."""
        with pytest.raises(ValueError, match="Question cannot be empty"):
            rag_engine.query("")

        with pytest.raises(ValueError, match="Question cannot be empty"):
            rag_engine.query("   ")

    def test_query_no_results(self, rag_engine: RAGEngine) -> None:
        """Test query when no relevant documents found."""
        rag_engine.vector_store.query.return_value = []

        response = rag_engine.query("Test question")

        assert "couldn't find any relevant information" in response

    def test_query_failure(self, rag_engine: RAGEngine) -> None:
        """Test error handling when query fails."""
        rag_engine.vector_store.query.side_effect = Exception("Query error")

        with pytest.raises(RuntimeError, match="Query failed"):
            rag_engine.query("Test question")

    def test_query_with_context(self, rag_engine: RAGEngine) -> None:
        """Test that query uses context from vector store."""
        # Mock vector store to return results with metadata
        rag_engine.vector_store.query.return_value = [
            {
                "text": "Memory allocation with malloc",
                "metadata": {
                    "source": "/path/to/memory.md",
                    "filename": "memory.md",
                    "chunk_preview": "Memory allocation with malloc is important",
                },
            },
            {
                "text": "Use free to deallocate",
                "metadata": {
                    "source": "/path/to/cleanup.md",
                    "filename": "cleanup.md",
                    "chunk_preview": "Use free to deallocate memory",
                },
            },
        ]

        response = rag_engine.query("How do I allocate memory?")

        # Verify response is generated
        assert "This is a test answer." in response
        # Verify vector store was queried
        rag_engine.vector_store.query.assert_called_once_with("How do I allocate memory?", k=4)

    def test_get_stats(self, rag_engine: RAGEngine) -> None:
        """Test getting system statistics."""
        stats = rag_engine.get_stats()

        assert "vector_store" in stats
        assert stats["llm_model"] == "test-model"
        assert stats["chunk_size"] == 1000
        assert stats["chunk_overlap"] == 200


class TestCollectionNameValidation:
    """Tests for collection name validation."""

    def test_valid_names(self) -> None:
        """Test valid collection names."""
        valid_names = [
            "my-notes",
            "work_docs",
            "project2024",
            "technical_documentation",
            "abc",  # minimum length
            "a" * 63,  # maximum length
            "test.collection",  # dots allowed in middle
            "test-123_456",  # mix of allowed chars
        ]

        for name in valid_names:
            is_valid, error = validate_collection_name(name)
            assert is_valid, f"'{name}' should be valid, got error: {error}"
            assert error == ""

    def test_invalid_empty(self) -> None:
        """Test empty collection name."""
        is_valid, error = validate_collection_name("")
        assert not is_valid
        assert "cannot be empty" in error

    def test_invalid_too_short(self) -> None:
        """Test collection name too short."""
        is_valid, error = validate_collection_name("ab")
        assert not is_valid
        assert "at least 3 characters" in error
        assert "ab" in error

    def test_invalid_too_long(self) -> None:
        """Test collection name too long."""
        long_name = "a" * 64
        is_valid, error = validate_collection_name(long_name)
        assert not is_valid
        assert "63 characters or less" in error
        assert "64" in error

    def test_invalid_starts_with_number(self) -> None:
        """Test collection name starting with number (now valid per ChromaDB)."""
        is_valid, error = validate_collection_name("2024-project")
        # ChromaDB allows starting with numbers
        assert is_valid
        assert error == ""

    def test_invalid_starts_with_hyphen(self) -> None:
        """Test collection name starting with hyphen."""
        is_valid, error = validate_collection_name("-notes")
        assert not is_valid
        assert "start with a letter or number" in error

    def test_invalid_starts_with_underscore(self) -> None:
        """Test collection name starting with underscore."""
        is_valid, error = validate_collection_name("_notes")
        assert not is_valid
        assert "start with a letter or number" in error

    def test_invalid_ends_with_hyphen(self) -> None:
        """Test collection name ending with hyphen."""
        is_valid, error = validate_collection_name("notes-")
        assert not is_valid
        assert "end with a letter or number" in error

    def test_invalid_contains_space(self) -> None:
        """Test collection name with space."""
        is_valid, error = validate_collection_name("my notes")
        assert not is_valid
        assert "invalid characters" in error
        assert "my notes" in error

    def test_invalid_contains_special_chars(self) -> None:
        """Test collection name with special characters."""
        invalid_names = [
            ("my@collection", "invalid characters"),
            ("test!", "end with a letter or number"),
            ("test$name", "invalid characters"),
        ]

        for name, expected_message in invalid_names:
            is_valid, error = validate_collection_name(name)
            assert not is_valid, f"'{name}' should be invalid"
            assert expected_message in error


class TestConfigManagement:
    """Tests for configuration management."""

    def test_get_config_path_local(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test getting local config path when it exists."""
        # Set up local config
        monkeypatch.chdir(tmp_path)
        local_config_dir = tmp_path / ".ragit"
        local_config_dir.mkdir()
        local_config = local_config_dir / "config.json"
        local_config.write_text("{}")

        config_path = get_config_path()
        assert config_path == local_config

    def test_get_config_path_home(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test getting home config path when local doesn't exist."""
        # Set working directory without local config
        monkeypatch.chdir(tmp_path)

        # Mock home directory
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        monkeypatch.setenv("HOME", str(home_dir))

        with patch("ragit.core.Path.home", return_value=home_dir):
            config_path = get_config_path()
            assert config_path == home_dir / ".ragit" / "config.json"

    def test_read_config_empty(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test reading config when file doesn't exist."""
        monkeypatch.chdir(tmp_path)
        with patch("ragit.core.Path.home", return_value=tmp_path):
            config = read_config()
            assert config == {}

    def test_read_config_success(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test reading config successfully."""
        monkeypatch.chdir(tmp_path)
        config_dir = tmp_path / ".ragit"
        config_dir.mkdir()
        config_file = config_dir / "config.json"
        config_data = {"default_collection": "test-collection"}
        config_file.write_text(json.dumps(config_data))

        config = read_config()
        assert config == config_data

    def test_read_config_invalid_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test reading config with invalid JSON."""
        monkeypatch.chdir(tmp_path)
        config_dir = tmp_path / ".ragit"
        config_dir.mkdir()
        config_file = config_dir / "config.json"
        config_file.write_text("invalid json{")

        config = read_config()
        assert config == {}  # Should return empty dict on error

    def test_write_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test writing config successfully."""
        monkeypatch.chdir(tmp_path)
        with patch("ragit.core.Path.home", return_value=tmp_path):
            config_data = {"default_collection": "my-collection", "version": "1.0"}
            write_config(config_data)

            # Verify file was written
            config_file = tmp_path / ".ragit" / "config.json"
            assert config_file.exists()

            # Verify content
            written_config = json.loads(config_file.read_text())
            assert written_config == config_data

    def test_get_default_collection_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test getting default collection when not set."""
        monkeypatch.chdir(tmp_path)
        with patch("ragit.core.Path.home", return_value=tmp_path):
            default = get_default_collection()
            assert default is None

    def test_get_default_collection_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test getting default collection when set."""
        monkeypatch.chdir(tmp_path)
        config_dir = tmp_path / ".ragit"
        config_dir.mkdir()
        config_file = config_dir / "config.json"
        config_file.write_text(json.dumps({"default_collection": "work-docs"}))

        default = get_default_collection()
        assert default == "work-docs"

    def test_set_default_collection(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test setting default collection."""
        monkeypatch.chdir(tmp_path)
        with patch("ragit.core.Path.home", return_value=tmp_path):
            set_default_collection("new-collection")

            # Verify config was written
            config_file = tmp_path / ".ragit" / "config.json"
            assert config_file.exists()

            config = json.loads(config_file.read_text())
            assert config["default_collection"] == "new-collection"
            assert "last_updated" in config
            assert config["version"] == "1.0"
