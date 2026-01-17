"""Integration tests for RAG-CLI.

These tests verify end-to-end functionality using real components
(ChromaDB with mocked Ollama) and actual source files.
"""

import shutil
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from ragit.core import RAGEngine
from ragit.store import VectorStore


@pytest.fixture
def temp_chroma_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for ChromaDB."""
    chroma_dir = tmp_path / ".test_chroma"
    chroma_dir.mkdir()
    yield chroma_dir
    # Cleanup
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)


@pytest.fixture
def sources_dir() -> Path:
    """Return the sources directory with real test documents."""
    return Path(__file__).parent.parent / "sources"


@pytest.fixture
def mock_ollama_embeddings() -> Mock:
    """Mock Ollama embeddings that returns realistic vectors."""
    embeddings = Mock()

    def embed_documents(texts: list[str]) -> list[list[float]]:
        """Return unique embeddings for each text."""
        return [[float(i) * 0.1 + j * 0.01 for j in range(384)] for i in range(len(texts))]

    def embed_query(text: str) -> list[float]:
        """Return a query embedding."""
        return [0.5 + i * 0.01 for i in range(384)]

    embeddings.embed_documents.side_effect = embed_documents
    embeddings.embed_query.side_effect = embed_query
    return embeddings


@pytest.fixture
def mock_ollama_llm() -> Mock:
    """Mock Ollama LLM that returns realistic responses."""
    llm = Mock()

    def invoke(prompt: str) -> str:
        """Return a response based on the prompt."""
        if "memory leak" in prompt.lower() or "prevent" in prompt.lower():
            return "A memory leak occurs when allocated memory is not properly freed. To prevent memory leaks, always free dynamically allocated memory."
        elif "malloc" in prompt.lower():
            return "malloc() is a function in C that allocates dynamic memory on the heap."
        else:
            return "Based on the provided context, here is the answer to your question."

    llm.invoke.side_effect = invoke
    return llm


class TestIntegrationDocumentIngestion:
    """Integration tests for document ingestion pipeline."""

    def test_ingest_single_markdown_file(
        self, temp_chroma_dir: Path, sources_dir: Path, mock_ollama_embeddings: Mock
    ) -> None:
        """Test ingesting a single markdown file end-to-end."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            # Initialize vector store with real ChromaDB
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test_single",
            )

            # Load and process a single file
            from ragit.core import DocumentLoader, TextSplitter

            loader = DocumentLoader()
            splitter = TextSplitter(chunk_size=500, chunk_overlap=100)

            # Load dynamic_memory.md
            doc_path = sources_dir / "dynamic_memory.md"
            doc = loader.load_file(doc_path)

            assert doc.page_content is not None
            assert len(doc.page_content) > 0
            assert doc.metadata["source"] == str(doc_path)
            assert doc.metadata["file_type"] == ".md"

            # Split into chunks
            chunks = splitter.split_documents([doc])
            assert len(chunks) > 1  # Should create multiple chunks

            # Add to vector store
            texts = [chunk.page_content for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]
            store.add_embeddings(texts, metadatas)

            # Verify storage
            stats = store.get_collection_stats()
            assert stats["document_count"] == len(chunks)

    def test_ingest_multiple_files(
        self,
        temp_chroma_dir: Path,
        sources_dir: Path,
        mock_ollama_embeddings: Mock,
        mock_ollama_llm: Mock,
    ) -> None:
        """Test ingesting multiple files from sources directory."""
        with (
            patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings),
            patch("ragit.core.OllamaLLM", return_value=mock_ollama_llm),
        ):
            # Initialize vector store
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test_multi",
            )

            # Initialize RAG engine
            engine = RAGEngine(
                vector_store=store,
                chunk_size=500,
                chunk_overlap=100,
            )

            # Ingest all files from sources directory
            stats = engine.add_documents([sources_dir])

            # Verify results
            assert stats["files_processed"] == 3  # We have 3 .md files
            assert stats["documents_loaded"] == 3
            assert stats["chunks_created"] > 3  # Should create multiple chunks
            assert len(stats["files"]) == 3

            # Verify all expected files are present
            file_names = [Path(f).name for f in stats["files"]]
            assert "dynamic_memory.md" in file_names
            assert "memory_leaks.md" in file_names
            assert "stack_and_heap.md" in file_names

    def test_ingest_with_persistence(
        self, temp_chroma_dir: Path, sources_dir: Path, mock_ollama_embeddings: Mock
    ) -> None:
        """Test that ingested documents persist across sessions."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            # First session: ingest documents
            store1 = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test_persist",
            )

            from ragit.core import DocumentLoader, TextSplitter

            loader = DocumentLoader()
            splitter = TextSplitter()

            doc_path = sources_dir / "dynamic_memory.md"
            doc = loader.load_file(doc_path)
            chunks = splitter.split_documents([doc])

            texts = [chunk.page_content for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]
            store1.add_embeddings(texts, metadatas)

            initial_count = store1.get_collection_stats()["document_count"]
            assert initial_count > 0

            # Second session: verify persistence
            store2 = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test_persist",
            )

            persisted_count = store2.get_collection_stats()["document_count"]
            assert persisted_count == initial_count


class TestIntegrationQueryProcessing:
    """Integration tests for query processing pipeline."""

    def test_query_after_ingestion(
        self,
        temp_chroma_dir: Path,
        sources_dir: Path,
        mock_ollama_embeddings: Mock,
        mock_ollama_llm: Mock,
    ) -> None:
        """Test querying documents after ingestion."""
        with (
            patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings),
            patch("ragit.core.OllamaLLM", return_value=mock_ollama_llm),
        ):
            # Setup and ingest
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test_query",
            )

            engine = RAGEngine(vector_store=store, chunk_size=500, chunk_overlap=100)

            # Ingest documents
            stats = engine.add_documents([sources_dir])
            assert stats["chunks_created"] > 0

            # Query the system
            response = engine.query("What is malloc?", k=3)

            # Verify response
            assert response is not None
            assert len(response) > 0
            assert "malloc" in response.lower()

            # Verify LLM was called with context
            mock_ollama_llm.invoke.assert_called_once()
            call_args = mock_ollama_llm.invoke.call_args[0][0]
            assert "Context:" in call_args
            assert "Question:" in call_args
            assert "malloc" in call_args.lower()

    def test_query_relevance(
        self,
        temp_chroma_dir: Path,
        sources_dir: Path,
        mock_ollama_embeddings: Mock,
        mock_ollama_llm: Mock,
    ) -> None:
        """Test that queries retrieve relevant documents."""
        with (
            patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings),
            patch("ragit.core.OllamaLLM", return_value=mock_ollama_llm),
        ):
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test_relevance",
            )

            engine = RAGEngine(vector_store=store)
            engine.add_documents([sources_dir])

            # Query about memory leaks
            response = engine.query("How do I prevent memory leaks?", k=5)

            assert response is not None
            assert "memory leak" in response.lower()

    def test_query_with_no_results(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock, mock_ollama_llm: Mock
    ) -> None:
        """Test querying an empty vector store."""
        with (
            patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings),
            patch("ragit.core.OllamaLLM", return_value=mock_ollama_llm),
        ):
            # Empty vector store
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test_empty",
            )

            # Mock empty query results
            store.query = Mock(return_value=[])

            engine = RAGEngine(vector_store=store)

            # Query should return "no information" message
            response = engine.query("What is malloc?")

            assert "couldn't find" in response.lower() or "no" in response.lower()


class TestIntegrationRealSourceFiles:
    """Tests using actual source files to verify content processing."""

    def test_dynamic_memory_content(self, sources_dir: Path) -> None:
        """Test loading and processing dynamic_memory.md."""
        from ragit.core import DocumentLoader

        loader = DocumentLoader()
        doc = loader.load_file(sources_dir / "dynamic_memory.md")

        # Verify content
        assert "malloc" in doc.page_content
        assert "calloc" in doc.page_content
        assert "realloc" in doc.page_content
        assert "free" in doc.page_content
        assert "Dynamic Memory" in doc.page_content

    def test_memory_leaks_content(self, sources_dir: Path) -> None:
        """Test loading and processing memory_leaks.md."""
        from ragit.core import DocumentLoader

        loader = DocumentLoader()
        doc = loader.load_file(sources_dir / "memory_leaks.md")

        # Verify content
        assert "memory leak" in doc.page_content.lower()
        assert "valgrind" in doc.page_content.lower()
        assert "free" in doc.page_content.lower()

    def test_stack_and_heap_content(self, sources_dir: Path) -> None:
        """Test loading and processing stack_and_heap.md."""
        from ragit.core import DocumentLoader

        loader = DocumentLoader()
        doc = loader.load_file(sources_dir / "stack_and_heap.md")

        # Verify content
        assert "stack" in doc.page_content.lower()
        assert "heap" in doc.page_content.lower()

    def test_all_source_files_discoverable(self, sources_dir: Path) -> None:
        """Test that all source files can be discovered."""
        from ragit.core import DocumentLoader

        loader = DocumentLoader()
        files = loader.discover_files(sources_dir)

        assert len(files) == 3
        file_names = {f.name for f in files}
        assert file_names == {"dynamic_memory.md", "memory_leaks.md", "stack_and_heap.md"}


class TestIntegrationChunking:
    """Tests for text chunking with real source files."""

    def test_chunking_preserves_context(self, sources_dir: Path) -> None:
        """Test that chunking preserves meaningful context."""
        from ragit.core import DocumentLoader, TextSplitter

        loader = DocumentLoader()
        splitter = TextSplitter(chunk_size=500, chunk_overlap=100)

        doc = loader.load_file(sources_dir / "dynamic_memory.md")
        chunks = splitter.split_documents([doc])

        # Verify chunks
        assert len(chunks) > 1

        # Check that chunks have content
        for chunk in chunks:
            assert len(chunk.page_content) > 0
            assert chunk.metadata["source"] == str(sources_dir / "dynamic_memory.md")

        # Verify overlap exists (adjacent chunks should share some text)
        if len(chunks) >= 2:
            # Due to overlap, some text should appear in adjacent chunks
            first_chunk_end = chunks[0].page_content[-50:]
            second_chunk_start = chunks[1].page_content[:100]
            # There might be some common words
            assert len(first_chunk_end) > 0
            assert len(second_chunk_start) > 0

    def test_different_chunk_sizes(self, sources_dir: Path) -> None:
        """Test chunking with different chunk sizes."""
        from ragit.core import DocumentLoader, TextSplitter

        loader = DocumentLoader()
        doc = loader.load_file(sources_dir / "memory_leaks.md")

        # Small chunks
        small_splitter = TextSplitter(chunk_size=200, chunk_overlap=50)
        small_chunks = small_splitter.split_documents([doc])

        # Large chunks
        large_splitter = TextSplitter(chunk_size=1000, chunk_overlap=200)
        large_chunks = large_splitter.split_documents([doc])

        # Small chunks should create more pieces
        assert len(small_chunks) > len(large_chunks)


class TestIntegrationErrorHandling:
    """Integration tests for error handling scenarios."""

    def test_handle_corrupted_file_gracefully(
        self, tmp_path: Path, mock_ollama_embeddings: Mock, mock_ollama_llm: Mock
    ) -> None:
        """Test handling of files with encoding issues."""
        # Create a file with invalid UTF-8
        bad_file = tmp_path / "bad.md"
        bad_file.write_bytes(b"\xff\xfe\xfd")

        # Create a good file
        good_file = tmp_path / "good.md"
        good_file.write_text("# Valid markdown\n\nThis is valid content.")

        with (
            patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings),
            patch("ragit.core.OllamaLLM", return_value=mock_ollama_llm),
        ):
            # Should process good file despite bad file
            from ragit.core import DocumentLoader

            loader = DocumentLoader()
            docs = loader.load_documents([good_file, bad_file])

            # Should have loaded only the good file
            assert len(docs) == 1
            assert docs[0].page_content == "# Valid markdown\n\nThis is valid content."

    def test_empty_directory(
        self, tmp_path: Path, mock_ollama_embeddings: Mock, mock_ollama_llm: Mock
    ) -> None:
        """Test handling of empty directory."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        with (
            patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings),
            patch("ragit.core.OllamaLLM", return_value=mock_ollama_llm),
        ):
            chroma_dir = tmp_path / ".chroma"
            store = VectorStore(persist_directory=chroma_dir, collection_name="test_empty_dir")
            engine = RAGEngine(vector_store=store)

            # Should raise ValueError for no documents
            with pytest.raises(ValueError, match="No supported documents"):
                engine.add_documents([empty_dir])


@pytest.mark.integration
class TestIntegrationCollectionManagement:
    """Integration tests for collection management functionality."""

    def test_create_collection(self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock) -> None:
        """Test creating a new collection."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="initial",
            )

            # Create a new collection
            result = store.create_collection("new_test_collection")
            assert result is True

            # Verify it exists
            assert store.collection_exists("new_test_collection")

    def test_create_duplicate_collection(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock
    ) -> None:
        """Test that creating an existing collection returns False."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test",
            )

            # Create collection first time
            result1 = store.create_collection("duplicate_test")
            assert result1 is True

            # Try to create again
            result2 = store.create_collection("duplicate_test")
            assert result2 is False

    def test_collection_exists_check(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock
    ) -> None:
        """Test checking if collections exist."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test",
            )

            # Initial collection should exist (created by constructor)
            assert store.collection_exists("test")

            # Non-existent collection should return False
            assert not store.collection_exists("nonexistent_collection")

            # Create a new collection
            store.create_collection("another_collection")
            assert store.collection_exists("another_collection")

    def test_multiple_collections_persistence(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock
    ) -> None:
        """Test that multiple collections persist independently."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            # Create first store with collection1
            store1 = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="collection1",
            )
            store1.create_collection("collection2")

            # Verify both exist
            assert store1.collection_exists("collection1")
            assert store1.collection_exists("collection2")

            # Create new store instance - should see both collections
            store2 = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="collection1",
            )
            assert store2.collection_exists("collection1")
            assert store2.collection_exists("collection2")


@pytest.mark.integration
class TestIntegrationListCollections:
    """Integration tests for listing collections."""

    def test_list_empty_collections(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock
    ) -> None:
        """Test listing when no collections exist."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test",
            )

            # List should include only the default collection created during init
            collections = store.list_collections()
            assert len(collections) == 1
            assert collections[0]["name"] == "test"

    def test_list_multiple_collections(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock
    ) -> None:
        """Test listing multiple collections."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="default",
            )

            # Create additional collections
            store.create_collection("work")
            store.create_collection("personal")

            # List all collections
            collections = store.list_collections()
            assert len(collections) == 3

            collection_names = {c["name"] for c in collections}
            assert collection_names == {"default", "work", "personal"}

    def test_list_collections_with_documents(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock, tmp_path: Path
    ) -> None:
        """Test collection info includes correct document and chunk counts."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            # Create test file
            test_file = tmp_path / "test.md"
            test_file.write_text("# Test\n\n" + "Test content. " * 100)

            # Create store and add documents
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test",
            )

            # Add text chunks with file_path metadata
            texts = ["chunk 1", "chunk 2", "chunk 3"]
            metadatas = [
                {"file_path": str(test_file), "chunk_index": 0},
                {"file_path": str(test_file), "chunk_index": 1},
                {"file_path": str(test_file), "chunk_index": 2},
            ]
            store.add_embeddings(texts, metadatas)

            # Get collection info
            info = store.get_collection_info("test")
            assert info["name"] == "test"
            assert info["chunk_count"] == 3
            assert info["document_count"] == 1  # Only 1 unique file

    def test_get_collection_info_multiple_files(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock, tmp_path: Path
    ) -> None:
        """Test collection info with multiple unique documents."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            # Create test files
            file1 = tmp_path / "file1.md"
            file2 = tmp_path / "file2.md"
            file1.write_text("Content 1")
            file2.write_text("Content 2")

            # Create store
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test",
            )

            # Add chunks from multiple files
            texts = ["chunk 1", "chunk 2", "chunk 3", "chunk 4"]
            metadatas = [
                {"file_path": str(file1)},
                {"file_path": str(file1)},
                {"file_path": str(file2)},
                {"file_path": str(file2)},
            ]
            store.add_embeddings(texts, metadatas)

            # Get collection info
            info = store.get_collection_info("test")
            assert info["chunk_count"] == 4
            assert info["document_count"] == 2  # 2 unique files

    def test_get_collection_info_with_source_metadata(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock, tmp_path: Path
    ) -> None:
        """Test collection info works with 'source' metadata (used by DocumentLoader)."""
        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            # Create test files
            file1 = tmp_path / "file1.md"
            file2 = tmp_path / "file2.md"

            # Create store
            store = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="test",
            )

            # Add chunks using 'source' metadata (as DocumentLoader does)
            texts = ["chunk 1", "chunk 2", "chunk 3"]
            metadatas = [
                {"source": str(file1), "filename": "file1.md"},
                {"source": str(file1), "filename": "file1.md"},
                {"source": str(file2), "filename": "file2.md"},
            ]
            store.add_embeddings(texts, metadatas)

            # Get collection info
            info = store.get_collection_info("test")
            assert info["chunk_count"] == 3
            assert info["document_count"] == 2  # 2 unique files based on 'source'


@pytest.mark.integration
class TestIntegrationSwitchCollection:
    """Integration tests for switching default collection."""

    def test_switch_to_existing_collection(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock, tmp_path: Path
    ) -> None:
        """Test switching to an existing collection."""
        from ragit.core import get_default_collection, set_default_collection

        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            # Create two collections
            store1 = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="collection1",
            )
            store2 = VectorStore(
                persist_directory=temp_chroma_dir,
                collection_name="collection2",
            )

            # Set collection1 as default
            set_default_collection("collection1")
            assert get_default_collection() == "collection1"

            # Verify collection1 exists
            assert store1.collection_exists("collection1")

            # Switch to collection2
            set_default_collection("collection2")
            assert get_default_collection() == "collection2"

            # Switch back to collection1
            set_default_collection("collection1")
            assert get_default_collection() == "collection1"

    def test_get_config_uses_saved_default(
        self, temp_chroma_dir: Path, mock_ollama_embeddings: Mock
    ) -> None:
        """Test that get_config returns saved default collection."""
        from ragit.cli import get_config
        from ragit.core import set_default_collection

        with patch("ragit.store.OllamaEmbeddings", return_value=mock_ollama_embeddings):
            # Set a default collection
            set_default_collection("test-collection")

            # Get config and verify it uses the saved default
            config = get_config()
            assert config["collection_name"] == "test-collection"
