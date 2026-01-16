"""Test configuration and fixtures for RAG-CLI tests."""

from pathlib import Path

import pytest


@pytest.fixture
def temp_persist_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for ChromaDB persistence.

    Args:
        tmp_path: Pytest's temporary directory fixture

    Returns:
        Path to temporary persist directory
    """
    persist_dir = tmp_path / ".chroma_db"
    persist_dir.mkdir(exist_ok=True)
    return persist_dir


@pytest.fixture
def sample_text_file(tmp_path: Path) -> Path:
    """Create a sample text file for testing.

    Args:
        tmp_path: Pytest's temporary directory fixture

    Returns:
        Path to sample text file
    """
    file_path = tmp_path / "sample.txt"
    file_path.write_text("This is a sample text file for testing.")
    return file_path


@pytest.fixture
def sample_markdown_file(tmp_path: Path) -> Path:
    """Create a sample markdown file for testing.

    Args:
        tmp_path: Pytest's temporary directory fixture

    Returns:
        Path to sample markdown file
    """
    file_path = tmp_path / "sample.md"
    content = """# Sample Document

This is a sample markdown document.

## Section 1

Some content here.

## Section 2

More content here.
"""
    file_path.write_text(content)
    return file_path


@pytest.fixture
def sample_directory(tmp_path: Path) -> Path:
    """Create a sample directory with multiple files.

    Args:
        tmp_path: Pytest's temporary directory fixture

    Returns:
        Path to sample directory
    """
    dir_path = tmp_path / "docs"
    dir_path.mkdir()

    (dir_path / "file1.txt").write_text("Content of file 1")
    (dir_path / "file2.md").write_text("# File 2\n\nMarkdown content")
    (dir_path / "file3.txt").write_text("Content of file 3")

    return dir_path
