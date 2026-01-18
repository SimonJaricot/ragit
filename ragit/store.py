"""Vector store management using ChromaDB.

This module handles ChromaDB client initialization and vector operations.
"""

import logging
import uuid
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from langchain_ollama import OllamaEmbeddings

logger = logging.getLogger(__name__)


class VectorStore:
    """Vector store for managing embeddings with ChromaDB and Ollama."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "default",
        embedding_model: str = "nomic-embed-text:137m-v1.5-fp16",
        ollama_base_url: str = "http://localhost:11434",
    ) -> None:
        """Initialize the vector store.

        Args:
            persist_directory: Directory for persistent storage
            collection_name: Name of the ChromaDB collection
            embedding_model: Ollama embedding model name
            ollama_base_url: Base URL for Ollama API

        Raises:
            ConnectionError: If unable to connect to ChromaDB or Ollama
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.ollama_base_url = ollama_base_url

        # Ensure persist directory exists
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initializing ChromaDB at {persist_directory}")

        try:
            # Initialize ChromaDB client
            self._client = chromadb.PersistentClient(
                path=str(persist_directory),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                ),
            )
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client: {e}")
            raise ConnectionError(f"Failed to initialize ChromaDB: {e}") from e

        logger.info(f"Initializing Ollama embeddings with model {embedding_model}")

        try:
            # Initialize Ollama embeddings
            self._embeddings = OllamaEmbeddings(
                model=embedding_model,
                base_url=ollama_base_url,
            )
        except Exception as e:
            logger.error(f"Failed to initialize Ollama embeddings: {e}")
            raise ConnectionError(f"Failed to initialize Ollama embeddings: {e}") from e

        # Get or create collection
        self._collection = self._get_or_create_collection()
        logger.info(f"Vector store initialized with collection '{collection_name}'")

    def _get_or_create_collection(self) -> chromadb.Collection:
        """Get or create a ChromaDB collection.

        Returns:
            ChromaDB collection instance

        Raises:
            RuntimeError: If collection creation fails
        """
        try:
            # Try to get existing collection
            collection = self._client.get_collection(name=self.collection_name)
            logger.info(f"Retrieved existing collection '{self.collection_name}'")
            return collection
        except Exception:
            # Collection doesn't exist, create it
            logger.info(f"Creating new collection '{self.collection_name}'")
            try:
                collection = self._client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                return collection
            except Exception as e:
                logger.error(f"Failed to create collection: {e}")
                raise RuntimeError(f"Failed to create collection: {e}") from e

    def add_embeddings(self, texts: list[str], metadatas: list[dict[str, Any]]) -> None:
        """Add text embeddings to the vector store.

        Args:
            texts: List of text chunks to embed
            metadatas: List of metadata dictionaries for each chunk

        Raises:
            ValueError: If texts and metadatas lists have different lengths
            RuntimeError: If embedding or storage fails
        """
        if len(texts) != len(metadatas):
            raise ValueError(f"Length mismatch: {len(texts)} texts but {len(metadatas)} metadatas")

        if not texts:
            logger.warning("No texts provided to add_embeddings")
            return

        logger.info(f"Adding {len(texts)} documents to vector store")

        try:
            # Generate embeddings using Ollama
            logger.debug("Generating embeddings with Ollama")
            embeddings = self._embeddings.embed_documents(texts)

            # Generate unique IDs for each document
            ids = [str(uuid.uuid4()) for _ in texts]

            # Add to ChromaDB collection
            self._collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids,
            )

            logger.info(f"Successfully added {len(texts)} documents")

        except Exception as e:
            logger.error(f"Failed to add embeddings: {e}")
            raise RuntimeError(f"Failed to add embeddings: {e}") from e

    def query(
        self, query_text: str, k: int = 4, filter_metadata: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Query the vector store for similar documents.

        Args:
            query_text: Query string
            k: Number of results to return
            filter_metadata: Optional metadata filter

        Returns:
            List of dictionaries containing document text, metadata, and distance

        Raises:
            ValueError: If k is less than 1
            RuntimeError: If query fails
        """
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")

        logger.info(f"Querying vector store with k={k}")

        try:
            # Generate query embedding
            query_embedding = self._embeddings.embed_query(query_text)

            # Query ChromaDB
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=filter_metadata,
                include=["documents", "metadatas", "distances"],
            )

            # Format results
            formatted_results = []
            if results["documents"] and results["documents"][0]:
                for i, doc in enumerate(results["documents"][0]):
                    formatted_results.append(
                        {
                            "text": doc,
                            "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                            "distance": results["distances"][0][i] if results["distances"] else 0.0,
                        }
                    )

            logger.info(f"Query returned {len(formatted_results)} results")
            return formatted_results

        except Exception as e:
            logger.error(f"Query failed: {e}")
            raise RuntimeError(f"Query failed: {e}") from e

    def get_collection_stats(self) -> dict[str, Any]:
        """Get statistics about the collection.

        Returns:
            Dictionary containing collection statistics

        Raises:
            RuntimeError: If stats retrieval fails
        """
        try:
            count = self._collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": str(self.persist_directory),
                "embedding_model": self.embedding_model_name,
            }
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            raise RuntimeError(f"Failed to get collection stats: {e}") from e

    def delete_collection(self) -> None:
        """Delete the current collection.

        Raises:
            RuntimeError: If deletion fails
        """
        try:
            logger.warning(f"Deleting collection '{self.collection_name}'")
            self._client.delete_collection(name=self.collection_name)
            logger.info(f"Collection '{self.collection_name}' deleted")
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            raise RuntimeError(f"Failed to delete collection: {e}") from e

    def delete_collection_by_name(self, collection_name: str) -> bool:
        """Delete a collection by name.

        Args:
            collection_name: Name of the collection to delete

        Returns:
            True if deleted successfully, False if collection doesn't exist

        Raises:
            RuntimeError: If deletion fails
        """
        if not self.collection_exists(collection_name):
            return False

        try:
            logger.warning(f"Deleting collection '{collection_name}'")
            self._client.delete_collection(name=collection_name)
            logger.info(f"Collection '{collection_name}' deleted successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection '{collection_name}': {e}")
            raise RuntimeError(f"Failed to delete collection: {e}") from e

    def collection_exists(self, collection_name: str) -> bool:
        """Check if a collection exists.

        Args:
            collection_name: Name of the collection to check

        Returns:
            True if collection exists, False otherwise
        """
        try:
            self._client.get_collection(name=collection_name)
            return True
        except Exception:
            return False

    def create_collection(self, collection_name: str) -> bool:
        """Create a new empty collection.

        Args:
            collection_name: Name of the collection to create

        Returns:
            True if created successfully, False if already exists

        Raises:
            RuntimeError: If creation fails
        """
        # Check if collection already exists
        if self.collection_exists(collection_name):
            return False

        try:
            logger.info(f"Creating new collection '{collection_name}'")
            self._client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"Collection '{collection_name}' created successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to create collection '{collection_name}': {e}")
            raise RuntimeError(f"Failed to create collection: {e}") from e

    def get_collection_info(self, collection_name: str) -> dict[str, Any]:
        """Get information about a specific collection.

        Args:
            collection_name: Name of the collection

        Returns:
            Dictionary with keys:
            - name: Collection name
            - chunk_count: Total number of chunks
            - document_count: Number of unique documents

        Raises:
            RuntimeError: If collection info retrieval fails
        """
        try:
            collection = self._client.get_collection(name=collection_name)
            chunk_count = collection.count()

            # Get unique document count by counting unique source/file_path values
            if chunk_count > 0:
                results = collection.get(include=["metadatas"])
                unique_files = set()
                if results["metadatas"]:
                    for metadata in results["metadatas"]:
                        if metadata:
                            # Support both 'source' (used by DocumentLoader) and 'file_path'
                            file_identifier = metadata.get("source") or metadata.get("file_path")
                            if file_identifier:
                                unique_files.add(file_identifier)
                document_count = len(unique_files)
            else:
                document_count = 0

            return {
                "name": collection_name,
                "chunk_count": chunk_count,
                "document_count": document_count,
            }
        except Exception as e:
            logger.error(f"Failed to get collection info for '{collection_name}': {e}")
            raise RuntimeError(f"Failed to get collection info: {e}") from e

    def list_collections(self) -> list[dict[str, Any]]:
        """List all collections with their statistics.

        Returns:
            List of dictionaries, each containing:
            - name: Collection name
            - chunk_count: Total number of chunks
            - document_count: Number of unique documents

        Raises:
            RuntimeError: If listing fails
        """
        try:
            collections = self._client.list_collections()
            result = []

            for collection in collections:
                info = self.get_collection_info(collection.name)
                result.append(info)

            logger.info(f"Listed {len(result)} collections")
            return result
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            raise RuntimeError(f"Failed to list collections: {e}") from e

    def find_documents(self, collection_name: str, pattern: str) -> list[dict[str, Any]]:
        """Find documents in collection matching pattern.

        Args:
            collection_name: Collection to search
            pattern: Filename or path pattern (supports wildcards like *.md)

        Returns:
            List of dicts with document info:
            - source: Document path/filename
            - chunk_ids: List of chunk IDs for this document
            - chunk_count: Number of chunks

        Raises:
            RuntimeError: If search fails
        """
        import fnmatch

        try:
            collection = self._client.get_collection(name=collection_name)
            results = collection.get(include=["metadatas"])

            # Group chunks by source document
            documents: dict[str, list[str]] = {}
            if results["ids"] and results["metadatas"]:
                for chunk_id, metadata in zip(results["ids"], results["metadatas"], strict=True):
                    if metadata:
                        source = metadata.get("source") or metadata.get("file_path")
                        if source and isinstance(source, str):
                            # Match pattern against both full path and just filename
                            filename = Path(source).name
                            if fnmatch.fnmatch(source, pattern) or fnmatch.fnmatch(
                                filename, pattern
                            ):
                                if source not in documents:
                                    documents[source] = []
                                documents[source].append(chunk_id)

            # Convert to list format
            result = [
                {
                    "source": source,
                    "chunk_ids": chunk_ids,
                    "chunk_count": len(chunk_ids),
                }
                for source, chunk_ids in documents.items()
            ]

            logger.info(
                f"Found {len(result)} documents matching pattern '{pattern}' in collection '{collection_name}'"
            )
            return result

        except Exception as e:
            logger.error(
                f"Failed to find documents matching '{pattern}' in collection '{collection_name}': {e}"
            )
            raise RuntimeError(f"Failed to find documents: {e}") from e

    def get_documents(self, collection_name: str) -> list[dict[str, Any]]:
        """Get all documents in a collection.

        Args:
            collection_name: Collection to retrieve documents from

        Returns:
            List of dicts with document info (sorted by source path):
            - source: Document path/filename
            - chunk_ids: List of chunk IDs for this document
            - chunk_count: Number of chunks

        Raises:
            RuntimeError: If retrieval fails
        """
        try:
            collection = self._client.get_collection(name=collection_name)
            results = collection.get(include=["metadatas"])

            # Group chunks by source document
            documents: dict[str, list[str]] = {}
            if results["ids"] and results["metadatas"]:
                for chunk_id, metadata in zip(results["ids"], results["metadatas"], strict=True):
                    if metadata:
                        source = metadata.get("source") or metadata.get("file_path")
                        if source and isinstance(source, str):
                            if source not in documents:
                                documents[source] = []
                            documents[source].append(chunk_id)

            # Convert to list format, sorted by source path
            result = sorted(
                [
                    {
                        "source": source,
                        "chunk_ids": chunk_ids,
                        "chunk_count": len(chunk_ids),
                    }
                    for source, chunk_ids in documents.items()
                ],
                key=lambda x: str(x["source"]),
            )

            logger.info(f"Retrieved {len(result)} documents from collection '{collection_name}'")
            return result

        except Exception as e:
            logger.error(f"Failed to get documents from collection '{collection_name}': {e}")
            raise RuntimeError(f"Failed to get documents: {e}") from e

    def delete_documents(self, collection_name: str, chunk_ids: list[str]) -> int:
        """Delete specific documents (chunks) from collection.

        Args:
            collection_name: Collection to delete from
            chunk_ids: List of chunk IDs to delete

        Returns:
            Number of chunks deleted

        Raises:
            RuntimeError: If deletion fails
        """
        if not chunk_ids:
            return 0

        try:
            collection = self._client.get_collection(name=collection_name)
            collection.delete(ids=chunk_ids)
            logger.info(f"Deleted {len(chunk_ids)} chunks from collection '{collection_name}'")
            return len(chunk_ids)
        except Exception as e:
            logger.error(
                f"Failed to delete {len(chunk_ids)} chunks from collection '{collection_name}': {e}"
            )
            raise RuntimeError(f"Failed to delete documents: {e}") from e
