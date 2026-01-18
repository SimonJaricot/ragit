"""Tests for CLI interface."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from ragit.cli import app, create_rag_engine, get_config

runner = CliRunner()


class TestConfig:
    """Tests for configuration loading."""

    def test_get_config_defaults(self) -> None:
        """Test getting configuration with defaults."""
        with patch.dict("os.environ", {}, clear=True):
            with patch("ragit.cli.get_default_collection", return_value=None):
                config = get_config()

                assert config["ollama_base_url"] == "http://localhost:11434"
                assert config["embedding_model"] == "nomic-embed-text:137m-v1.5-fp16"
                assert config["llm_model"] == "deepseek-r1:32b"
                assert config["persist_directory"] == "./.chroma_db"
                assert config["collection_name"] == "default"

    def test_get_config_from_env(self) -> None:
        """Test getting configuration from environment variables."""
        env_vars = {
            "OLLAMA_BASE_URL": "http://custom:11434",
            "EMBEDDING_MODEL": "custom-embed",
            "LLM_MODEL": "custom-llm",
            "PERSIST_DIRECTORY": "./custom_db",
            "COLLECTION_NAME": "custom",
        }

        with patch.dict("os.environ", env_vars, clear=True):
            with patch("ragit.cli.get_default_collection", return_value=None):
                config = get_config()

                assert config["ollama_base_url"] == "http://custom:11434"
                assert config["embedding_model"] == "custom-embed"
                assert config["llm_model"] == "custom-llm"
                assert config["persist_directory"] == "./custom_db"
                assert config["collection_name"] == "custom"

    def test_get_config_with_saved_default(self) -> None:
        """Test getting configuration with saved default collection."""
        with patch.dict("os.environ", {}, clear=True):
            with patch("ragit.cli.get_default_collection", return_value="my-collection"):
                config = get_config()

                assert config["collection_name"] == "my-collection"

    def test_get_config_saved_default_overrides_env(self) -> None:
        """Test saved default collection takes precedence over environment variable."""
        with patch.dict("os.environ", {"COLLECTION_NAME": "env-collection"}, clear=True):
            with patch("ragit.cli.get_default_collection", return_value="saved-collection"):
                config = get_config()

                assert config["collection_name"] == "saved-collection"


class TestCLICommands:
    """Tests for CLI commands."""

    def test_version_command(self) -> None:
        """Test --version flag."""
        result = runner.invoke(app, ["--version"])

        assert result.exit_code == 0
        assert "ragit version" in result.stdout
        assert "0.1.0" in result.stdout

    def test_help_command(self) -> None:
        """Test --help flag."""
        result = runner.invoke(app, ["--help"])

        assert result.exit_code == 0
        assert "local-first" in result.stdout or "Ollama" in result.stdout

    def test_add_help(self) -> None:
        """Test add command help."""
        result = runner.invoke(app, ["add", "--help"])

        assert result.exit_code == 0
        assert "Add documents" in result.stdout
        assert "markdown" in result.stdout.lower()

    def test_ask_help(self) -> None:
        """Test ask command help."""
        result = runner.invoke(app, ["ask", "--help"])

        assert result.exit_code == 0
        assert "Ask a question" in result.stdout


class TestAddCommand:
    """Tests for add command."""

    @pytest.fixture
    def mock_engine(self) -> Mock:
        """Create mock RAG engine."""
        engine = Mock()
        engine.add_documents.return_value = {
            "files_processed": 3,
            "documents_loaded": 3,
            "chunks_created": 10,
            "files": ["file1.txt", "file2.md", "file3.txt"],
        }
        return engine

    def test_add_command_success(self, mock_engine: Mock, sample_directory: Path) -> None:
        """Test successful add command."""
        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["add", str(sample_directory)])

            assert result.exit_code == 0
            assert "Documents added successfully" in result.stdout
            assert "Files processed: 3" in result.stdout
            assert "Chunks created: 10" in result.stdout
            mock_engine.add_documents.assert_called_once()

    def test_add_command_with_collection(self, mock_engine: Mock, sample_text_file: Path) -> None:
        """Test add command with custom collection."""
        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["add", str(sample_text_file), "--collection", "test"])

            assert result.exit_code == 0
            assert "Documents added successfully" in result.stdout

    def test_add_command_nonexistent_path(self) -> None:
        """Test add command with non-existent path."""
        result = runner.invoke(app, ["add", "/nonexistent/path"])

        assert result.exit_code != 0
        # Typer will catch the path validation error

    def test_add_command_value_error(self, sample_directory: Path) -> None:
        """Test add command when no valid documents found."""
        mock_engine = Mock()
        mock_engine.add_documents.side_effect = ValueError("No documents found")

        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["add", str(sample_directory)])

            assert result.exit_code == 1
            assert "Error" in result.stdout

    def test_add_command_unexpected_error(self, sample_directory: Path) -> None:
        """Test add command with unexpected error."""
        mock_engine = Mock()
        mock_engine.add_documents.side_effect = Exception("Unexpected error")

        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["add", str(sample_directory)])

            assert result.exit_code == 1
            assert "error" in result.stdout.lower()


class TestAskCommand:
    """Tests for ask command."""

    @pytest.fixture
    def mock_engine(self) -> Mock:
        """Create mock RAG engine."""
        engine = Mock()
        engine.query.return_value = "This is the answer to your question."
        return engine

    def test_ask_command_success(self, mock_engine: Mock) -> None:
        """Test successful ask command."""
        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["ask", "What is this about?"])

            assert result.exit_code == 0
            assert "What is this about?" in result.stdout
            assert "This is the answer" in result.stdout
            mock_engine.query.assert_called_once_with("What is this about?", k=4)

    def test_ask_command_with_k(self, mock_engine: Mock) -> None:
        """Test ask command with custom k value."""
        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["ask", "Test question", "--results", "10"])

            assert result.exit_code == 0
            mock_engine.query.assert_called_once_with("Test question", k=10)

    def test_ask_command_with_collection(self, mock_engine: Mock) -> None:
        """Test ask command with custom collection."""
        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["ask", "Test?", "--collection", "mycollection"])

            assert result.exit_code == 0
            mock_engine.query.assert_called_once()

    def test_ask_command_value_error(self) -> None:
        """Test ask command with validation error."""
        mock_engine = Mock()
        mock_engine.query.side_effect = ValueError("Empty question")

        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["ask", "test"])

            assert result.exit_code == 1
            assert "Error" in result.stdout

    def test_ask_command_unexpected_error(self) -> None:
        """Test ask command with unexpected error."""
        mock_engine = Mock()
        mock_engine.query.side_effect = Exception("Unexpected error")

        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["ask", "test"])

            assert result.exit_code == 1
            assert "error" in result.stdout.lower()

    def test_ask_command_markdown_rendering(self) -> None:
        """Test that ask command uses markdown rendering."""
        mock_engine = Mock()
        # Response with markdown formatting
        mock_engine.query.return_value = """
**Bold text** and *italic text*

- List item 1
- List item 2

`code snippet`
"""

        with patch("ragit.cli.create_rag_engine", return_value=mock_engine):
            result = runner.invoke(app, ["ask", "test markdown"])

            # Should succeed
            assert result.exit_code == 0
            # Response should be in output (markdown is rendered by Rich)
            assert "test markdown" in result.stdout or "Answer" in result.stdout


class TestSwitchCommand:
    """Tests for switch command."""

    @pytest.fixture
    def mock_store(self) -> Mock:
        """Create mock vector store."""
        store = Mock()
        store.collection_exists.return_value = True
        return store

    def test_switch_command_success(self, mock_store: Mock) -> None:
        """Test successful switch command."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.set_default_collection") as mock_set_default,
            patch("ragit.cli.validate_collection_name", return_value=(True, None)),
        ):
            result = runner.invoke(app, ["switch", "my-collection"])

            assert result.exit_code == 0
            assert "Switched to collection 'my-collection'" in result.stdout
            mock_set_default.assert_called_once_with("my-collection")
            mock_store.collection_exists.assert_called_once_with("my-collection")

    def test_switch_command_collection_not_exists(self, mock_store: Mock) -> None:
        """Test switch command with non-existent collection."""
        mock_store.collection_exists.return_value = False

        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.validate_collection_name", return_value=(True, None)),
        ):
            result = runner.invoke(app, ["switch", "nonexistent"])

            assert result.exit_code == 1
            assert "does not exist" in result.stdout
            mock_store.collection_exists.assert_called_once_with("nonexistent")

    def test_switch_command_invalid_name(self) -> None:
        """Test switch command with invalid collection name."""
        with patch(
            "ragit.cli.validate_collection_name",
            return_value=(False, "Invalid name"),
        ):
            result = runner.invoke(app, ["switch", "ab"])

            assert result.exit_code == 1
            assert "Error" in result.stdout

    def test_switch_command_connection_error(self, mock_store: Mock) -> None:
        """Test switch command with connection error."""
        with patch("ragit.cli.VectorStore", side_effect=ConnectionError("Cannot connect")):
            result = runner.invoke(app, ["switch", "my-collection"])

            assert result.exit_code == 1
            assert "Error" in result.stdout
            assert "Ollama" in result.stdout

    def test_switch_command_unexpected_error(self, mock_store: Mock) -> None:
        """Test switch command with unexpected error."""
        with patch("ragit.cli.VectorStore", side_effect=Exception("Unexpected")):
            result = runner.invoke(app, ["switch", "my-collection"])

            assert result.exit_code == 1
            assert "error" in result.stdout.lower()


class TestRemoveCommand:
    """Tests for remove command."""

    @pytest.fixture
    def mock_store(self) -> Mock:
        """Create mock vector store."""
        store = Mock()
        store.collection_exists.return_value = True
        store.get_collection_info.return_value = {
            "name": "test",
            "chunk_count": 10,
            "document_count": 2,
        }
        store.delete_collection_by_name.return_value = True
        store.find_documents.return_value = [
            {"source": "/path/to/doc1.md", "chunk_ids": ["id1", "id2"], "chunk_count": 2},
            {"source": "/path/to/doc2.md", "chunk_ids": ["id3", "id4"], "chunk_count": 2},
        ]
        store.delete_documents.return_value = 4
        return store

    def test_remove_collection_with_force(self, mock_store: Mock) -> None:
        """Test removing entire collection with --force flag."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.validate_collection_name", return_value=(True, None)),
            patch("ragit.cli.get_default_collection", return_value=None),
        ):
            result = runner.invoke(app, ["remove", "-c", "test", "--force"])

            assert result.exit_code == 0
            assert "deleted" in result.stdout.lower()
            mock_store.collection_exists.assert_called_once_with("test")
            mock_store.get_collection_info.assert_called_once_with("test")
            mock_store.delete_collection_by_name.assert_called_once_with("test")

    def test_remove_collection_with_confirmation(self, mock_store: Mock) -> None:
        """Test removing collection with user confirmation."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.validate_collection_name", return_value=(True, None)),
            patch("ragit.cli.get_default_collection", return_value=None),
            patch("ragit.cli.Confirm.ask", return_value=True),
        ):
            result = runner.invoke(app, ["remove", "-c", "test"])

            assert result.exit_code == 0
            assert "deleted" in result.stdout.lower()
            mock_store.delete_collection_by_name.assert_called_once_with("test")

    def test_remove_collection_cancelled(self, mock_store: Mock) -> None:
        """Test removing collection when user cancels."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.validate_collection_name", return_value=(True, None)),
            patch("ragit.cli.get_default_collection", return_value=None),
            patch("ragit.cli.Confirm.ask", return_value=False),
        ):
            result = runner.invoke(app, ["remove", "-c", "test"])

            assert result.exit_code == 0
            assert "cancelled" in result.stdout.lower()
            mock_store.delete_collection_by_name.assert_not_called()

    def test_remove_collection_not_exists(self, mock_store: Mock) -> None:
        """Test removing collection that doesn't exist."""
        mock_store.collection_exists.return_value = False

        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.validate_collection_name", return_value=(True, None)),
        ):
            result = runner.invoke(app, ["remove", "-c", "nonexistent", "--force"])

            assert result.exit_code == 1
            assert "not found" in result.stdout.lower()
            mock_store.delete_collection_by_name.assert_not_called()

    def test_remove_collection_invalid_name(self, mock_store: Mock) -> None:
        """Test removing collection with invalid name."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch(
                "ragit.cli.validate_collection_name",
                return_value=(False, "Invalid collection name"),
            ),
        ):
            result = runner.invoke(app, ["remove", "-c", "ab", "--force"])

            assert result.exit_code == 1
            assert "Error" in result.stdout
            mock_store.delete_collection_by_name.assert_not_called()

    def test_remove_default_collection(self, mock_store: Mock) -> None:
        """Test removing default collection clears config."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.validate_collection_name", return_value=(True, None)),
            patch("ragit.cli.get_default_collection", return_value="test"),
            patch("ragit.cli.clear_default_collection") as mock_clear,
        ):
            result = runner.invoke(app, ["remove", "-c", "test", "--force"])

            assert result.exit_code == 0
            assert "deleted" in result.stdout.lower()
            mock_clear.assert_called_once()

    def test_remove_document_success(self, mock_store: Mock) -> None:
        """Test removing document with --force flag."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="test"),
        ):
            result = runner.invoke(app, ["remove", "-d", "doc1.md", "--force"])

            assert result.exit_code == 0
            assert "Removed" in result.stdout
            mock_store.find_documents.assert_called_once_with("test", "doc1.md")
            mock_store.delete_documents.assert_called_once()

    def test_remove_document_with_collection(self, mock_store: Mock) -> None:
        """Test removing document from specific collection."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.Confirm.ask", return_value=True),
        ):
            result = runner.invoke(app, ["remove", "-c", "work-docs", "-d", "report.md"])

            assert result.exit_code == 0
            assert "Removed" in result.stdout
            mock_store.find_documents.assert_called_once_with("work-docs", "report.md")

    def test_remove_document_with_pattern(self, mock_store: Mock) -> None:
        """Test removing documents with pattern matching."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="test"),
        ):
            result = runner.invoke(app, ["remove", "-d", "*.md", "--force"])

            assert result.exit_code == 0
            mock_store.find_documents.assert_called_once_with("test", "*.md")

    def test_remove_document_no_matches(self, mock_store: Mock) -> None:
        """Test removing document when no matches found."""
        mock_store.find_documents.return_value = []

        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="test"),
        ):
            result = runner.invoke(app, ["remove", "-d", "nonexistent.md", "--force"])

            assert result.exit_code == 1
            assert "No documents matching" in result.stdout

    def test_remove_document_no_default_collection(self, mock_store: Mock) -> None:
        """Test removing document when no default collection set."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value=None),
        ):
            result = runner.invoke(app, ["remove", "-d", "doc.md", "--force"])

            assert result.exit_code == 1
            assert "No default collection" in result.stdout

    def test_remove_document_collection_not_exists(self, mock_store: Mock) -> None:
        """Test removing document from non-existent collection."""
        mock_store.collection_exists.return_value = False

        with patch("ragit.cli.VectorStore", return_value=mock_store):
            result = runner.invoke(app, ["remove", "-c", "nonexistent", "-d", "doc.md", "--force"])

            assert result.exit_code == 1
            assert "not found" in result.stdout.lower()

    def test_remove_no_options(self) -> None:
        """Test remove command without sufficient options."""
        result = runner.invoke(app, ["remove"])

        assert result.exit_code == 1
        assert "Missing required options" in result.stdout

    def test_remove_collection_connection_error(self) -> None:
        """Test remove command with connection error."""
        with patch("ragit.cli.VectorStore", side_effect=ConnectionError("Cannot connect")):
            result = runner.invoke(app, ["remove", "-c", "test", "--force"])

            assert result.exit_code == 1
            assert "Error" in result.stdout
            assert "Ollama" in result.stdout

    def test_remove_collection_runtime_error(self, mock_store: Mock) -> None:
        """Test remove command with runtime error."""
        mock_store.delete_collection_by_name.side_effect = RuntimeError("Delete failed")

        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.validate_collection_name", return_value=(True, None)),
            patch("ragit.cli.get_default_collection", return_value=None),
        ):
            result = runner.invoke(app, ["remove", "-c", "test", "--force"])

            assert result.exit_code == 1
            assert "Failed to remove" in result.stdout

    def test_remove_document_cancelled(self, mock_store: Mock) -> None:
        """Test removing document when user cancels."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="test"),
            patch("ragit.cli.Confirm.ask", return_value=False),
        ):
            result = runner.invoke(app, ["remove", "-d", "doc.md"])

            assert result.exit_code == 0
            assert "cancelled" in result.stdout.lower()
            mock_store.delete_documents.assert_not_called()


class TestShowCommand:
    """Tests for show command."""

    @pytest.fixture
    def mock_store(self) -> Mock:
        """Create mock vector store."""
        store = Mock()
        store.collection_exists.return_value = True
        store.get_documents.return_value = [
            {"source": "/path/to/doc1.md", "chunk_ids": ["id1", "id2"], "chunk_count": 2},
            {"source": "/path/to/doc2.md", "chunk_ids": ["id3", "id4", "id5"], "chunk_count": 3},
        ]
        return store

    def test_show_with_default_collection(self, mock_store: Mock) -> None:
        """Test show command with default collection."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="default"),
        ):
            result = runner.invoke(app, ["show"])

            assert result.exit_code == 0
            assert "doc1.md" in result.stdout
            assert "doc2.md" in result.stdout
            assert "/path/to/doc1.md" in result.stdout
            assert "/path/to/doc2.md" in result.stdout
            assert "2 documents" in result.stdout or "Total: 2" in result.stdout
            mock_store.get_documents.assert_called_once_with("default")

    def test_show_with_specific_collection(self, mock_store: Mock) -> None:
        """Test show command with specific collection."""
        with patch("ragit.cli.VectorStore", return_value=mock_store):
            result = runner.invoke(app, ["show", "-c", "work-docs"])

            assert result.exit_code == 0
            assert "doc1.md" in result.stdout
            assert "doc2.md" in result.stdout
            assert "/path/to/doc1.md" in result.stdout
            assert "/path/to/doc2.md" in result.stdout
            mock_store.get_documents.assert_called_once_with("work-docs")

    def test_show_empty_collection(self, mock_store: Mock) -> None:
        """Test show command with empty collection."""
        mock_store.get_documents.return_value = []

        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="empty"),
        ):
            result = runner.invoke(app, ["show"])

            assert result.exit_code == 0
            assert "empty" in result.stdout.lower()

    def test_show_no_default_collection(self, mock_store: Mock) -> None:
        """Test show command when no default collection set."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value=None),
        ):
            result = runner.invoke(app, ["show"])

            assert result.exit_code == 1
            assert "No default collection" in result.stdout

    def test_show_collection_not_exists(self, mock_store: Mock) -> None:
        """Test show command with non-existent collection."""
        mock_store.collection_exists.return_value = False

        with patch("ragit.cli.VectorStore", return_value=mock_store):
            result = runner.invoke(app, ["show", "-c", "nonexistent"])

            assert result.exit_code == 1
            assert "not found" in result.stdout.lower()

    def test_show_connection_error(self) -> None:
        """Test show command with connection error."""
        with patch("ragit.cli.VectorStore", side_effect=ConnectionError("Cannot connect")):
            result = runner.invoke(app, ["show", "-c", "test"])

            assert result.exit_code == 1
            assert "Error" in result.stdout
            assert "Ollama" in result.stdout

    def test_show_runtime_error(self, mock_store: Mock) -> None:
        """Test show command with runtime error."""
        mock_store.get_documents.side_effect = RuntimeError("Failed to get documents")

        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="test"),
        ):
            result = runner.invoke(app, ["show"])

            assert result.exit_code == 1
            assert "Failed to show documents" in result.stdout


class TestStatsCommand:
    """Tests for stats command."""

    @pytest.fixture
    def mock_store(self) -> Mock:
        """Create mock vector store."""
        store = Mock()
        store.collection_exists.return_value = True
        store.get_collection_info.return_value = {
            "name": "default",
            "chunk_count": 30,
            "document_count": 3,
        }
        store.get_documents.return_value = [
            {"source": "/path/to/doc1.md", "chunk_ids": ["id1", "id2"], "chunk_count": 2},
            {"source": "/path/to/doc2.md", "chunk_ids": ["id3", "id4", "id5"], "chunk_count": 3},
            {"source": "/path/to/doc3.txt", "chunk_ids": ["id6"], "chunk_count": 1},
        ]
        return store

    def test_stats_with_default_collection(self, mock_store: Mock) -> None:
        """Test stats command with default collection."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="default"),
        ):
            result = runner.invoke(app, ["stats"])

            assert result.exit_code == 0
            assert "default" in result.stdout
            assert "Documents" in result.stdout
            assert "Chunks" in result.stdout
            assert "30" in result.stdout
            assert "3" in result.stdout
            mock_store.get_collection_info.assert_called_once_with("default")

    def test_stats_with_specific_collection(self, mock_store: Mock) -> None:
        """Test stats command with specific collection."""
        with patch("ragit.cli.VectorStore", return_value=mock_store):
            result = runner.invoke(app, ["stats", "-c", "work-docs"])

            assert result.exit_code == 0
            assert "Documents" in result.stdout
            assert "Chunks" in result.stdout
            mock_store.get_collection_info.assert_called_once_with("work-docs")

    def test_stats_shows_file_types(self, mock_store: Mock) -> None:
        """Test stats command shows file type distribution."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="default"),
        ):
            result = runner.invoke(app, ["stats"])

            assert result.exit_code == 0
            assert "File Types" in result.stdout
            assert ".md" in result.stdout
            assert ".txt" in result.stdout

    def test_stats_shows_models(self, mock_store: Mock) -> None:
        """Test stats command shows model configuration."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="default"),
        ):
            result = runner.invoke(app, ["stats"])

            assert result.exit_code == 0
            assert "Embedding model" in result.stdout
            assert "LLM model" in result.stdout

    def test_stats_empty_collection(self, mock_store: Mock) -> None:
        """Test stats command with empty collection."""
        mock_store.get_collection_info.return_value = {
            "name": "empty",
            "chunk_count": 0,
            "document_count": 0,
        }
        mock_store.get_documents.return_value = []

        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="empty"),
        ):
            result = runner.invoke(app, ["stats"])

            assert result.exit_code == 0
            assert "0" in result.stdout

    def test_stats_no_default_collection(self, mock_store: Mock) -> None:
        """Test stats command when no default collection set."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value=None),
        ):
            result = runner.invoke(app, ["stats"])

            assert result.exit_code == 1
            assert "No default collection" in result.stdout

    def test_stats_collection_not_exists(self, mock_store: Mock) -> None:
        """Test stats command with non-existent collection."""
        mock_store.collection_exists.return_value = False

        with patch("ragit.cli.VectorStore", return_value=mock_store):
            result = runner.invoke(app, ["stats", "-c", "nonexistent"])

            assert result.exit_code == 1
            assert "not found" in result.stdout.lower()

    def test_stats_connection_error(self) -> None:
        """Test stats command with connection error."""
        with patch("ragit.cli.VectorStore", side_effect=ConnectionError("Cannot connect")):
            result = runner.invoke(app, ["stats", "-c", "test"])

            assert result.exit_code == 1
            assert "Error" in result.stdout
            assert "Ollama" in result.stdout

    def test_stats_runtime_error(self, mock_store: Mock) -> None:
        """Test stats command with runtime error."""
        mock_store.get_collection_info.side_effect = RuntimeError("Failed to get info")

        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.get_default_collection", return_value="test"),
        ):
            result = runner.invoke(app, ["stats"])

            assert result.exit_code == 1
            assert "Failed to get statistics" in result.stdout


class TestCreateRAGEngine:
    """Tests for RAG engine creation."""

    @pytest.fixture
    def mock_store(self) -> Mock:
        """Create mock vector store."""
        return Mock()

    @pytest.fixture
    def mock_rag_engine(self) -> Mock:
        """Create mock RAG engine."""
        return Mock()

    def test_create_rag_engine_success(self, mock_store: Mock, mock_rag_engine: Mock) -> None:
        """Test successful RAG engine creation."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store),
            patch("ragit.cli.RAGEngine", return_value=mock_rag_engine),
        ):
            engine = create_rag_engine()

            assert engine == mock_rag_engine

    def test_create_rag_engine_with_custom_collection(
        self, mock_store: Mock, mock_rag_engine: Mock
    ) -> None:
        """Test RAG engine creation with custom collection."""
        with (
            patch("ragit.cli.VectorStore", return_value=mock_store) as mock_vs,
            patch("ragit.cli.RAGEngine", return_value=mock_rag_engine),
        ):
            engine = create_rag_engine("custom_collection")

            assert engine == mock_rag_engine
            # Verify VectorStore was called with custom collection
            call_kwargs = mock_vs.call_args.kwargs
            assert call_kwargs["collection_name"] == "custom_collection"

    def test_create_rag_engine_connection_error(self) -> None:
        """Test RAG engine creation with connection error."""
        from click.exceptions import Exit

        with patch("ragit.cli.VectorStore", side_effect=ConnectionError("Cannot connect")):
            with pytest.raises(Exit) as exc_info:
                create_rag_engine()

            assert exc_info.value.exit_code == 1

    def test_create_rag_engine_unexpected_error(self) -> None:
        """Test RAG engine creation with unexpected error."""
        from click.exceptions import Exit

        with patch("ragit.cli.VectorStore", side_effect=Exception("Unexpected")):
            with pytest.raises(Exit) as exc_info:
                create_rag_engine()

            assert exc_info.value.exit_code == 1
