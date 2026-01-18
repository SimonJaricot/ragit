"""Tests for vector store functionality."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from ragit.store import VectorStore


@pytest.fixture
def mock_chromadb_client() -> Mock:
    """Mock ChromaDB client."""
    client = Mock()
    collection = Mock()
    collection.count.return_value = 0
    client.get_collection.side_effect = Exception("Collection not found")
    client.create_collection.return_value = collection
    return client


@pytest.fixture
def mock_embeddings() -> Mock:
    """Mock Ollama embeddings."""
    embeddings = Mock()
    embeddings.embed_documents.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    embeddings.embed_query.return_value = [0.1, 0.2, 0.3]
    return embeddings


@pytest.fixture
def vector_store(
    temp_persist_dir: Path, mock_chromadb_client: Mock, mock_embeddings: Mock
) -> VectorStore:
    """Create a VectorStore instance with mocked dependencies."""
    with (
        patch("ragit.store.chromadb.PersistentClient", return_value=mock_chromadb_client),
        patch("ragit.store.OllamaEmbeddings", return_value=mock_embeddings),
    ):
        store = VectorStore(
            persist_directory=temp_persist_dir,
            collection_name="test_collection",
        )
        return store


def test_vector_store_initialization(
    temp_persist_dir: Path, mock_chromadb_client: Mock, mock_embeddings: Mock
) -> None:
    """Test VectorStore initialization."""
    with (
        patch("ragit.store.chromadb.PersistentClient", return_value=mock_chromadb_client),
        patch("ragit.store.OllamaEmbeddings", return_value=mock_embeddings),
    ):
        store = VectorStore(
            persist_directory=temp_persist_dir,
            collection_name="test_collection",
            embedding_model="test-model",
            ollama_base_url="http://test:11434",
        )

        assert store.persist_directory == temp_persist_dir
        assert store.collection_name == "test_collection"
        assert store.embedding_model_name == "test-model"
        assert store.ollama_base_url == "http://test:11434"
        assert temp_persist_dir.exists()


def test_vector_store_initialization_creates_directory(
    tmp_path: Path, mock_chromadb_client: Mock, mock_embeddings: Mock
) -> None:
    """Test that VectorStore creates persist directory if it doesn't exist."""
    persist_dir = tmp_path / "new_chroma_db"
    assert not persist_dir.exists()

    with (
        patch("ragit.store.chromadb.PersistentClient", return_value=mock_chromadb_client),
        patch("ragit.store.OllamaEmbeddings", return_value=mock_embeddings),
    ):
        VectorStore(persist_directory=persist_dir)

    assert persist_dir.exists()


def test_get_or_create_collection_creates_new(
    temp_persist_dir: Path, mock_chromadb_client: Mock, mock_embeddings: Mock
) -> None:
    """Test collection creation when it doesn't exist."""
    with (
        patch("ragit.store.chromadb.PersistentClient", return_value=mock_chromadb_client),
        patch("ragit.store.OllamaEmbeddings", return_value=mock_embeddings),
    ):
        VectorStore(persist_directory=temp_persist_dir, collection_name="new_collection")

    mock_chromadb_client.get_collection.assert_called_once_with(name="new_collection")
    mock_chromadb_client.create_collection.assert_called_once()


def test_get_or_create_collection_gets_existing(
    temp_persist_dir: Path, mock_embeddings: Mock
) -> None:
    """Test retrieving existing collection."""
    client = Mock()
    existing_collection = Mock()
    client.get_collection.return_value = existing_collection

    with (
        patch("ragit.store.chromadb.PersistentClient", return_value=client),
        patch("ragit.store.OllamaEmbeddings", return_value=mock_embeddings),
    ):
        VectorStore(persist_directory=temp_persist_dir, collection_name="existing")

    client.get_collection.assert_called_once_with(name="existing")
    client.create_collection.assert_not_called()


def test_add_embeddings_success(vector_store: VectorStore) -> None:
    """Test successful addition of embeddings."""
    texts = ["Document 1", "Document 2"]
    metadatas = [{"source": "file1.txt"}, {"source": "file2.txt"}]

    vector_store.add_embeddings(texts, metadatas)

    vector_store._embeddings.embed_documents.assert_called_once_with(texts)
    vector_store._collection.add.assert_called_once()

    # Verify the call arguments
    call_args = vector_store._collection.add.call_args
    assert call_args.kwargs["documents"] == texts
    assert call_args.kwargs["metadatas"] == metadatas
    assert len(call_args.kwargs["ids"]) == 2
    assert len(call_args.kwargs["embeddings"]) == 2


def test_add_embeddings_length_mismatch(vector_store: VectorStore) -> None:
    """Test that mismatched texts and metadatas raises ValueError."""
    texts = ["Document 1", "Document 2"]
    metadatas = [{"source": "file1.txt"}]  # Only one metadata

    with pytest.raises(ValueError, match="Length mismatch"):
        vector_store.add_embeddings(texts, metadatas)


def test_add_embeddings_empty_list(vector_store: VectorStore) -> None:
    """Test adding empty lists does nothing."""
    vector_store.add_embeddings([], [])

    vector_store._embeddings.embed_documents.assert_not_called()
    vector_store._collection.add.assert_not_called()


def test_add_embeddings_failure(vector_store: VectorStore) -> None:
    """Test error handling when embedding fails."""
    vector_store._embeddings.embed_documents.side_effect = Exception("Ollama error")

    with pytest.raises(RuntimeError, match="Failed to add embeddings"):
        vector_store.add_embeddings(["Document 1"], [{"source": "file1.txt"}])


def test_query_success(vector_store: VectorStore) -> None:
    """Test successful query."""
    # Mock query results
    vector_store._collection.query.return_value = {
        "documents": [["Document 1", "Document 2"]],
        "metadatas": [[{"source": "file1.txt"}, {"source": "file2.txt"}]],
        "distances": [[0.1, 0.2]],
    }

    results = vector_store.query("test query", k=2)

    assert len(results) == 2
    assert results[0]["text"] == "Document 1"
    assert results[0]["metadata"] == {"source": "file1.txt"}
    assert results[0]["distance"] == 0.1
    assert results[1]["text"] == "Document 2"
    assert results[1]["metadata"] == {"source": "file2.txt"}
    assert results[1]["distance"] == 0.2

    vector_store._embeddings.embed_query.assert_called_once_with("test query")
    vector_store._collection.query.assert_called_once()


def test_query_with_filter(vector_store: VectorStore) -> None:
    """Test query with metadata filter."""
    vector_store._collection.query.return_value = {
        "documents": [["Document 1"]],
        "metadatas": [[{"source": "file1.txt"}]],
        "distances": [[0.1]],
    }

    filter_metadata = {"source": "file1.txt"}
    vector_store.query("test query", k=1, filter_metadata=filter_metadata)

    call_args = vector_store._collection.query.call_args
    assert call_args.kwargs["where"] == filter_metadata


def test_query_invalid_k(vector_store: VectorStore) -> None:
    """Test query with invalid k value."""
    with pytest.raises(ValueError, match="k must be at least 1"):
        vector_store.query("test query", k=0)


def test_query_empty_results(vector_store: VectorStore) -> None:
    """Test query returning no results."""
    vector_store._collection.query.return_value = {
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    results = vector_store.query("test query", k=5)

    assert len(results) == 0


def test_query_failure(vector_store: VectorStore) -> None:
    """Test error handling when query fails."""
    vector_store._embeddings.embed_query.side_effect = Exception("Ollama error")

    with pytest.raises(RuntimeError, match="Query failed"):
        vector_store.query("test query")


def test_get_collection_stats(vector_store: VectorStore) -> None:
    """Test getting collection statistics."""
    vector_store._collection.count.return_value = 42

    stats = vector_store.get_collection_stats()

    assert stats["collection_name"] == "test_collection"
    assert stats["document_count"] == 42
    assert "persist_directory" in stats
    assert stats["embedding_model"] == "nomic-embed-text:137m-v1.5-fp16"


def test_get_collection_stats_failure(vector_store: VectorStore) -> None:
    """Test error handling when getting stats fails."""
    vector_store._collection.count.side_effect = Exception("Database error")

    with pytest.raises(RuntimeError, match="Failed to get collection stats"):
        vector_store.get_collection_stats()


def test_delete_collection(vector_store: VectorStore) -> None:
    """Test collection deletion."""
    vector_store.delete_collection()

    vector_store._client.delete_collection.assert_called_once_with(name="test_collection")


def test_delete_collection_failure(vector_store: VectorStore) -> None:
    """Test error handling when deletion fails."""
    vector_store._client.delete_collection.side_effect = Exception("Delete error")

    with pytest.raises(RuntimeError, match="Failed to delete collection"):
        vector_store.delete_collection()


def test_get_collection_info_empty(vector_store: VectorStore) -> None:
    """Test getting info for empty collection."""
    mock_collection = Mock()
    mock_collection.count.return_value = 0
    # Reset the side_effect and set return_value for this specific test
    vector_store._client.get_collection = Mock(return_value=mock_collection)

    info = vector_store.get_collection_info("empty_collection")

    assert info["name"] == "empty_collection"
    assert info["chunk_count"] == 0
    assert info["document_count"] == 0


def test_get_collection_info_with_documents(vector_store: VectorStore) -> None:
    """Test getting info for collection with documents."""
    mock_collection = Mock()
    mock_collection.count.return_value = 10
    mock_collection.get.return_value = {
        "metadatas": [
            {"file_path": "/path/to/file1.md"},
            {"file_path": "/path/to/file1.md"},  # Same file, multiple chunks
            {"file_path": "/path/to/file2.md"},
            {"file_path": "/path/to/file2.md"},
            {"file_path": "/path/to/file3.md"},
        ]
    }
    # Reset the side_effect and set return_value for this specific test
    vector_store._client.get_collection = Mock(return_value=mock_collection)

    info = vector_store.get_collection_info("test_collection")

    assert info["name"] == "test_collection"
    assert info["chunk_count"] == 10
    assert info["document_count"] == 3  # 3 unique files


def test_get_collection_info_failure(vector_store: VectorStore) -> None:
    """Test error handling when getting collection info fails."""
    vector_store._client.get_collection.side_effect = Exception("Collection not found")

    with pytest.raises(RuntimeError, match="Failed to get collection info"):
        vector_store.get_collection_info("nonexistent")


def test_list_collections_empty(vector_store: VectorStore) -> None:
    """Test listing collections when none exist."""
    vector_store._client.list_collections.return_value = []

    collections = vector_store.list_collections()

    assert len(collections) == 0
    assert collections == []


def test_list_collections_multiple(vector_store: VectorStore) -> None:
    """Test listing multiple collections."""
    mock_col1 = Mock()
    mock_col1.name = "collection1"
    mock_col1.count.return_value = 5

    mock_col2 = Mock()
    mock_col2.name = "collection2"
    mock_col2.count.return_value = 10

    vector_store._client.list_collections.return_value = [mock_col1, mock_col2]

    # Mock get_collection for get_collection_info calls
    def get_collection_side_effect(name: str) -> Mock:
        if name == "collection1":
            col = Mock()
            col.count.return_value = 5
            col.get.return_value = {"metadatas": [{"file_path": "/file1.md"}]}
            return col
        elif name == "collection2":
            col = Mock()
            col.count.return_value = 10
            col.get.return_value = {
                "metadatas": [{"file_path": "/file2.md"}, {"file_path": "/file3.md"}]
            }
            return col
        raise Exception("Collection not found")

    vector_store._client.get_collection.side_effect = get_collection_side_effect

    collections = vector_store.list_collections()

    assert len(collections) == 2
    assert collections[0]["name"] == "collection1"
    assert collections[0]["chunk_count"] == 5
    assert collections[0]["document_count"] == 1
    assert collections[1]["name"] == "collection2"
    assert collections[1]["chunk_count"] == 10
    assert collections[1]["document_count"] == 2


def test_list_collections_failure(vector_store: VectorStore) -> None:
    """Test error handling when listing collections fails."""
    vector_store._client.list_collections.side_effect = Exception("Database error")

    with pytest.raises(RuntimeError, match="Failed to list collections"):
        vector_store.list_collections()


def test_delete_collection_by_name(vector_store: VectorStore) -> None:
    """Test deleting collection by name successfully."""
    # Reset side_effect and make collection exist
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = Mock()

    result = vector_store.delete_collection_by_name("other-collection")

    assert result is True
    vector_store._client.delete_collection.assert_called_once_with(name="other-collection")


def test_delete_collection_by_name_not_exists(vector_store: VectorStore) -> None:
    """Test deleting non-existent collection."""
    # Keep side_effect that raises exception
    result = vector_store.delete_collection_by_name("nonexistent")

    assert result is False
    vector_store._client.delete_collection.assert_not_called()


def test_delete_collection_by_name_failure(vector_store: VectorStore) -> None:
    """Test deleting collection with failure."""
    # Reset side_effect for get, but set side_effect for delete
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = Mock()
    vector_store._client.delete_collection.side_effect = Exception("Delete failed")

    with pytest.raises(RuntimeError, match="Failed to delete collection"):
        vector_store.delete_collection_by_name("test-collection")


def test_find_documents(vector_store: VectorStore) -> None:
    """Test finding documents by pattern."""
    mock_collection = Mock()
    mock_collection.get.return_value = {
        "ids": ["id1", "id2", "id3", "id4"],
        "metadatas": [
            {"source": "/path/to/file1.md"},
            {"source": "/path/to/file1.md"},
            {"source": "/path/to/file2.md"},
            {"source": "/path/to/other.txt"},
        ],
    }
    # Reset side_effect
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = mock_collection

    # Test exact filename match
    results = vector_store.find_documents("test", "file1.md")

    assert len(results) == 1
    assert results[0]["source"] == "/path/to/file1.md"
    assert results[0]["chunk_count"] == 2
    assert len(results[0]["chunk_ids"]) == 2


def test_find_documents_wildcard(vector_store: VectorStore) -> None:
    """Test finding documents with wildcard pattern."""
    mock_collection = Mock()
    mock_collection.get.return_value = {
        "ids": ["id1", "id2", "id3"],
        "metadatas": [
            {"source": "/path/to/report-2024.md"},
            {"source": "/path/to/report-2025.md"},
            {"source": "/path/to/notes.txt"},
        ],
    }
    # Reset side_effect
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = mock_collection

    # Test wildcard pattern
    results = vector_store.find_documents("test", "report-*.md")

    assert len(results) == 2
    sources = [r["source"] for r in results]
    assert "/path/to/report-2024.md" in sources
    assert "/path/to/report-2025.md" in sources


def test_find_documents_no_match(vector_store: VectorStore) -> None:
    """Test finding documents with no matches."""
    mock_collection = Mock()
    mock_collection.get.return_value = {
        "ids": ["id1", "id2"],
        "metadatas": [
            {"source": "/path/to/file1.md"},
            {"source": "/path/to/file2.md"},
        ],
    }
    # Reset side_effect
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = mock_collection

    results = vector_store.find_documents("test", "nonexistent.txt")

    assert len(results) == 0


def test_find_documents_failure(vector_store: VectorStore) -> None:
    """Test finding documents with failure."""
    # Keep side_effect that raises exception
    with pytest.raises(RuntimeError, match="Failed to find documents"):
        vector_store.find_documents("test", "*.md")


def test_get_documents(vector_store: VectorStore) -> None:
    """Test getting all documents from collection."""
    mock_collection = Mock()
    mock_collection.get.return_value = {
        "ids": ["id1", "id2", "id3", "id4"],
        "metadatas": [
            {"source": "/path/to/file1.md"},
            {"source": "/path/to/file1.md"},
            {"source": "/path/to/file2.md"},
            {"source": "/path/to/file3.txt"},
        ],
    }
    # Reset side_effect
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = mock_collection

    results = vector_store.get_documents("test")

    assert len(results) == 3
    # Should be sorted by source path
    assert results[0]["source"] == "/path/to/file1.md"
    assert results[0]["chunk_count"] == 2
    assert results[1]["source"] == "/path/to/file2.md"
    assert results[1]["chunk_count"] == 1
    assert results[2]["source"] == "/path/to/file3.txt"
    assert results[2]["chunk_count"] == 1


def test_get_documents_empty(vector_store: VectorStore) -> None:
    """Test getting documents from empty collection."""
    mock_collection = Mock()
    mock_collection.get.return_value = {"ids": [], "metadatas": []}
    # Reset side_effect
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = mock_collection

    results = vector_store.get_documents("test")

    assert len(results) == 0


def test_get_documents_with_file_path_metadata(vector_store: VectorStore) -> None:
    """Test getting documents with file_path metadata key."""
    mock_collection = Mock()
    mock_collection.get.return_value = {
        "ids": ["id1", "id2"],
        "metadatas": [
            {"file_path": "/docs/file1.md"},
            {"file_path": "/docs/file2.md"},
        ],
    }
    # Reset side_effect
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = mock_collection

    results = vector_store.get_documents("test")

    assert len(results) == 2
    assert results[0]["source"] == "/docs/file1.md"
    assert results[1]["source"] == "/docs/file2.md"


def test_get_documents_failure(vector_store: VectorStore) -> None:
    """Test getting documents with failure."""
    # Keep side_effect that raises exception
    with pytest.raises(RuntimeError, match="Failed to get documents"):
        vector_store.get_documents("test")


def test_delete_documents(vector_store: VectorStore) -> None:
    """Test deleting documents by chunk IDs."""
    mock_collection = Mock()
    # Reset side_effect
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = mock_collection

    chunk_ids = ["id1", "id2", "id3"]
    result = vector_store.delete_documents("test", chunk_ids)

    assert result == 3
    mock_collection.delete.assert_called_once_with(ids=chunk_ids)


def test_delete_documents_empty(vector_store: VectorStore) -> None:
    """Test deleting with empty chunk ID list."""
    result = vector_store.delete_documents("test", [])

    assert result == 0
    # delete_documents returns early for empty list, so delete should not be called on any collection


def test_delete_documents_failure(vector_store: VectorStore) -> None:
    """Test deleting documents with failure."""
    mock_collection = Mock()
    mock_collection.delete.side_effect = Exception("Delete failed")
    # Reset side_effect for get
    vector_store._client.get_collection.side_effect = None
    vector_store._client.get_collection.return_value = mock_collection

    with pytest.raises(RuntimeError, match="Failed to delete documents"):
        vector_store.delete_documents("test", ["id1", "id2"])
