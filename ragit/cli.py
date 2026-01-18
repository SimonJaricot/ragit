"""CLI interface for RAG-CLI.

This module defines the command-line interface using Typer.
"""

import os
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Confirm

from ragit.core import (
    RAGEngine,
    clear_default_collection,
    get_default_collection,
    set_default_collection,
    validate_collection_name,
)
from ragit.store import VectorStore

# Load environment variables
load_dotenv()

# Initialize Rich console for pretty output
console = Console()

# Create Typer app
app = typer.Typer(
    name="ragit",
    help="""A local-first CLI for Retrieval-Augmented Generation using Ollama

QUICK START
  ragit add ./docs              Add documents to default collection
  ragit ask "your question"     Ask questions about your documents
  ragit list                    View all collections
  ragit                         Start interactive mode

For detailed help on any command: ragit <command> --help
""",
    add_completion=False,
)


def version_callback(value: bool) -> None:
    """Print version information."""
    if value:
        from ragit import __version__

        console.print(f"[bold cyan]ragit[/bold cyan] version [green]{__version__}[/green]")
        raise typer.Exit()


def get_config() -> dict[str, str]:
    """Load configuration from environment variables and user config.

    Returns:
        Dictionary containing configuration values
    """
    # Get default collection from config file, fallback to env var, then "default"
    default_collection = get_default_collection() or os.getenv("COLLECTION_NAME") or "default"

    return {
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "nomic-embed-text:137m-v1.5-fp16"),
        "llm_model": os.getenv("LLM_MODEL", "deepseek-r1:32b"),
        "persist_directory": os.getenv("PERSIST_DIRECTORY", "./.chroma_db"),
        "collection_name": default_collection,
    }


def create_rag_engine(collection_name: str | None = None) -> RAGEngine:
    """Create a RAGEngine instance with configuration.

    Args:
        collection_name: Optional collection name override

    Returns:
        Configured RAGEngine instance

    Raises:
        typer.Exit: If initialization fails
    """
    config = get_config()
    if collection_name:
        config["collection_name"] = collection_name

    try:
        # Initialize vector store
        vector_store = VectorStore(
            persist_directory=Path(config["persist_directory"]),
            collection_name=config["collection_name"],
            embedding_model=config["embedding_model"],
            ollama_base_url=config["ollama_base_url"],
        )

        # Initialize RAG engine
        engine = RAGEngine(
            vector_store=vector_store,
            llm_model=config["llm_model"],
            ollama_base_url=config["ollama_base_url"],
        )

        return engine

    except ConnectionError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Make sure Ollama is running:[/yellow] ollama serve")
        console.print("[yellow]And required models are pulled:[/yellow]")
        console.print(f"  ollama pull {config['embedding_model']}")
        console.print(f"  ollama pull {config['llm_model']}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Error initializing RAG system:[/bold red] {e}")
        raise typer.Exit(1)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool | None = typer.Option(
        None,
        "--version",
        "-v",
        help="Show version and exit",
        callback=version_callback,
        is_eager=True,
    ),
) -> None:
    """Main callback - enters interactive mode when no command is provided."""
    # If no command provided, enter interactive mode
    if ctx.invoked_subcommand is None:
        interactive()


@app.command()
def add(
    path: Path = typer.Argument(
        ...,
        exists=True,
        help="File or directory path to add to the RAG system",
    ),
    collection: str = typer.Option(
        None,
        "--collection",
        "-c",
        help="Collection name (default: from .env or 'default')",
    ),
) -> None:
    """Add documents to the RAG system.

    Supports markdown (.md) and text (.txt) files.

    Examples:
        ragit add ./sources
        ragit add ./document.md
        ragit add ./docs --collection my-docs
    """
    console.print(
        Panel.fit(
            f"[bold cyan]Adding documents from:[/bold cyan] {path}",
            border_style="cyan",
        )
    )

    try:
        engine = create_rag_engine(collection)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Processing documents...", total=None)

            stats = engine.add_documents([path])

            progress.update(task, completed=True)

        # Display results
        console.print("\n[bold green]✓ Documents added successfully![/bold green]")
        console.print(f"  Files processed: [cyan]{stats['files_processed']}[/cyan]")
        console.print(f"  Documents loaded: [cyan]{stats['documents_loaded']}[/cyan]")
        console.print(f"  Chunks created: [cyan]{stats['chunks_created']}[/cyan]")

        if stats["files_processed"] > 0:
            console.print("\n[dim]Files:[/dim]")
            for file in stats["files"][:5]:  # Show first 5
                console.print(f"  [dim]• {file}[/dim]")
            if len(stats["files"]) > 5:
                console.print(f"  [dim]... and {len(stats['files']) - 5} more[/dim]")

    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def ask(
    question: str = typer.Argument(
        ...,
        help="Question to ask about your documents",
    ),
    collection: str = typer.Option(
        None,
        "--collection",
        "-c",
        help="Collection name (default: from .env or 'default')",
    ),
    k: int = typer.Option(
        4,
        "--results",
        "-k",
        help="Number of relevant chunks to retrieve",
        min=1,
        max=20,
    ),
) -> None:
    """Ask a question about your documents.

    Examples:
        ragit ask "How do pointers work?"
        ragit ask "Explain memory allocation" --results 10
        ragit ask "What is malloc?" --collection my-docs
    """
    try:
        engine = create_rag_engine(collection)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Generating answer...", total=None)

            answer = engine.query(question, k=k)

            progress.update(task, completed=True)

        # Display question and answer
        console.print(
            Panel(
                f"[bold cyan]Q:[/bold cyan] {question}",
                border_style="cyan",
            )
        )

        # Render answer as markdown
        markdown = Markdown(answer)
        console.print(
            Panel(
                markdown,
                border_style="green",
                title="[bold green]Answer[/bold green]",
                title_align="left",
            )
        )

    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def create(
    collection: str = typer.Argument(..., help="Name of the collection to create"),
    set_default: bool = typer.Option(
        False,
        "--set-default",
        "-d",
        help="Set this collection as default",
    ),
) -> None:
    """Create a new empty collection.

    Collection names must:
    - Be 3-63 characters long
    - Start with a letter or underscore
    - Contain only letters, numbers, underscores, and hyphens

    Examples:
        ragit create my-collection
        ragit create work-docs --set-default
    """
    # Validate collection name
    is_valid, error_message = validate_collection_name(collection)
    if not is_valid:
        console.print(f"[bold red]Error:[/bold red] {error_message}")
        console.print("\n[yellow]Examples of valid names:[/yellow]")
        console.print("  • my_notes")
        console.print("  • work-docs")
        console.print("  • project_2024")
        raise typer.Exit(1)

    config = get_config()

    try:
        # Create a VectorStore instance to access ChromaDB
        vector_store = VectorStore(
            persist_directory=Path(config["persist_directory"]),
            collection_name=config["collection_name"],  # Use temp collection for init
            embedding_model=config["embedding_model"],
            ollama_base_url=config["ollama_base_url"],
        )

        # Check if collection already exists
        if vector_store.collection_exists(collection):
            console.print(f"[bold red]Error:[/bold red] Collection '{collection}' already exists")
            console.print("\n[yellow]To view existing collection:[/yellow]")
            console.print(f"  ragit show -c {collection}")
            console.print(f"  ragit stats -c {collection}")
            console.print("\n[yellow]To remove and recreate:[/yellow]")
            console.print(f"  ragit remove -c {collection}")
            console.print(f"  ragit create {collection}")
            raise typer.Exit(1)

        # Create the collection
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(f"Creating collection '{collection}'...", total=None)
            vector_store.create_collection(collection)
            progress.update(task, completed=True)

        # Success message
        console.print(
            f"\n[bold green]✓[/bold green] Collection '{collection}' created successfully"
        )

        # Set as default if requested
        if set_default:
            set_default_collection(collection)
            console.print("[bold green]✓[/bold green] Set as default collection")
            console.print("\nThis collection will be used for all commands unless -c is specified.")
            console.print("\n[bold]Next steps:[/bold]")
            console.print("  • Add documents:    [cyan]ragit add <path>[/cyan]")
            console.print("  • View info:        [cyan]ragit stats[/cyan]")
        else:
            console.print("\nThe collection is ready to receive documents.")
            console.print("\n[bold]Next steps:[/bold]")
            console.print(f"  • Add documents:    [cyan]ragit add <path> -c {collection}[/cyan]")
            console.print(f"  • Set as default:   [cyan]ragit switch {collection}[/cyan]")
            console.print(f"  • View info:        [cyan]ragit stats -c {collection}[/cyan]")

    except typer.Exit:
        # Let typer.Exit bubble up without catching
        raise
    except ConnectionError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Make sure Ollama is running:[/yellow] ollama serve")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print("[bold red]Error:[/bold red] Failed to create collection")
        console.print(f"{e}")
        console.print("\n[yellow]Check:[/yellow]")
        console.print("  • ChromaDB is running")
        console.print(f"  • Write permissions for: {config['persist_directory']}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command(name="list")
def list_collections() -> None:
    """List all collections with document counts."""
    from rich.table import Table

    from ragit.core import get_default_collection

    config = get_config()

    try:
        # Create a VectorStore instance to access ChromaDB
        vector_store = VectorStore(
            persist_directory=Path(config["persist_directory"]),
            collection_name=config["collection_name"],
            embedding_model=config["embedding_model"],
            ollama_base_url=config["ollama_base_url"],
        )

        # Get all collections
        collections = vector_store.list_collections()

        # Handle empty state
        if not collections:
            console.print("\n[yellow]No collections found.[/yellow]\n")
            console.print("Create your first collection by adding documents:")
            console.print("  [cyan]ragit add <path> -c <collection-name>[/cyan]\n")
            console.print("Or add to the default collection:")
            console.print("  [cyan]ragit add <path>[/cyan]")
            return

        # Get default collection
        default_collection = get_default_collection()

        # Sort: default first, then alphabetically
        if default_collection:
            collections.sort(key=lambda x: (x["name"] != default_collection, x["name"].lower()))
        else:
            collections.sort(key=lambda x: x["name"].lower())

        # Create table
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("Collection", style="white", no_wrap=True)
        table.add_column("Documents", justify="right", style="green")
        table.add_column("Chunks", justify="right", style="blue")

        # Add rows
        total_docs = 0
        total_chunks = 0
        for col in collections:
            name = col["name"]
            docs = col["document_count"]
            chunks = col["chunk_count"]

            # Add asterisk for default collection
            if name == default_collection:
                name = f"* {name}"

            table.add_row(
                name,
                f"{docs:,}",
                f"{chunks:,}",
            )

            total_docs += docs
            total_chunks += chunks

        # Display table
        console.print()
        console.print(table)
        console.print()

        # Display summary
        col_word = "collection" if len(collections) == 1 else "collections"
        doc_word = "document" if total_docs == 1 else "documents"
        chunk_word = "chunk" if total_chunks == 1 else "chunks"
        console.print(
            f"Total: {len(collections)} {col_word}, {total_docs:,} {doc_word}, {total_chunks:,} {chunk_word}"
        )

        if default_collection:
            console.print("[dim]* indicates default collection[/dim]")

    except ConnectionError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Make sure Ollama is running:[/yellow] ollama serve")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print("[bold red]Error:[/bold red] Failed to list collections")
        console.print(f"{e}")
        console.print("\n[yellow]Check:[/yellow]")
        console.print(f"  • ChromaDB is accessible at: {config['persist_directory']}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def remove(
    collection: str | None = typer.Option(
        None, "-c", "--collection", help="Collection to remove or remove from"
    ),
    document: str | None = typer.Option(
        None, "-d", "--document", help="Document pattern to remove from collection"
    ),
    force: bool = typer.Option(False, "-f", "--force", help="Skip confirmation prompt"),
) -> None:
    """Remove a collection or document(s) from a collection.

    Examples:
        ragit remove -c old-docs                    # Remove entire collection
        ragit remove -c work-docs -d report.md      # Remove specific document
        ragit remove -d notes.txt                   # Remove from default collection
        ragit remove -c work-docs -d "2023-*.md"    # Remove with pattern
    """
    # Validate options
    if not collection and not document:
        console.print("[bold red]Error:[/bold red] Missing required options")
        console.print("\n[yellow]Usage:[/yellow]")
        console.print("  ragit remove -c <collection>                # Remove collection")
        console.print(
            "  ragit remove -d <document>                  # Remove document from default"
        )
        console.print(
            "  ragit remove -c <collection> -d <document>  # Remove document from collection"
        )
        raise typer.Exit(1)

    config = get_config()

    # Determine collection to use
    if document and not collection:
        # Use default collection
        collection = get_default_collection()
        if not collection:
            console.print(
                "[bold red]Error:[/bold red] No default collection set and -c not specified"
            )
            console.print("\n[yellow]Options:[/yellow]")
            console.print("  • Set default: [cyan]ragit switch <collection>[/cyan]")
            console.print(
                "  • Specify collection: [cyan]ragit remove -c <collection> -d <document>[/cyan]"
            )
            raise typer.Exit(1)

    try:
        # Create VectorStore instance
        vector_store = VectorStore(
            persist_directory=Path(config["persist_directory"]),
            collection_name=config["collection_name"],
            embedding_model=config["embedding_model"],
            ollama_base_url=config["ollama_base_url"],
        )

        # Mode 1: Remove entire collection
        if not document:
            # At this point, collection must be set (validated at line 551)
            assert collection is not None
            # Validate collection name
            is_valid, error_message = validate_collection_name(collection)
            if not is_valid:
                console.print(f"[bold red]Error:[/bold red] {error_message}")
                raise typer.Exit(1)

            # Check if collection exists
            if not vector_store.collection_exists(collection):
                console.print(f"[bold red]Error:[/bold red] Collection '{collection}' not found")
                console.print("\n[yellow]Available collections:[/yellow]")
                console.print("  [cyan]ragit list[/cyan]")
                raise typer.Exit(1)

            # Get collection info for confirmation
            info = vector_store.get_collection_info(collection)
            doc_count = info["document_count"]
            chunk_count = info["chunk_count"]

            # Check if this is the default collection
            default_collection = get_default_collection()
            is_default = collection == default_collection

            # Confirmation prompt
            if not force:
                console.print(
                    f"\n[bold red]WARNING:[/bold red] You are about to delete collection '{collection}'"
                )
                console.print("\nThis will permanently delete:")
                console.print(f"  • {doc_count:,} document{'s' if doc_count != 1 else ''}")
                console.print(f"  • {chunk_count:,} chunk{'s' if chunk_count != 1 else ''}")
                console.print("  • All associated embeddings")
                if is_default:
                    console.print("\n[yellow]Note:[/yellow] This is your default collection")
                console.print("\n[bold]This action cannot be undone.[/bold]")

                confirmed = Confirm.ask("\nAre you sure you want to continue?", default=False)
                if not confirmed:
                    console.print("\nOperation cancelled.")
                    raise typer.Exit(0)

            # Delete collection
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task(f"Deleting collection '{collection}'...", total=None)
                vector_store.delete_collection_by_name(collection)
                progress.update(task, completed=True)

            # Clear default if needed
            if is_default:
                clear_default_collection()

            # Success message
            console.print(
                f"\n[bold green]✓[/bold green] Collection '{collection}' has been deleted"
            )
            console.print(
                f"\nDeleted: {doc_count:,} document{'s' if doc_count != 1 else ''}, {chunk_count:,} chunk{'s' if chunk_count != 1 else ''}"
            )
            if is_default:
                console.print(
                    "\n[yellow]Note:[/yellow] Default collection cleared. Use [cyan]ragit switch[/cyan] to set a new default."
                )

        # Mode 2: Remove document(s) from collection
        else:
            # At this point, collection must be set (validated at lines 566-578)
            assert collection is not None
            # Check if collection exists
            if not vector_store.collection_exists(collection):
                console.print(f"[bold red]Error:[/bold red] Collection '{collection}' not found")
                console.print("\n[yellow]Available collections:[/yellow]")
                console.print("  [cyan]ragit list[/cyan]")
                raise typer.Exit(1)

            # Find matching documents
            documents = vector_store.find_documents(collection, document)

            if not documents:
                console.print(
                    f"[bold red]Error:[/bold red] No documents matching '{document}' found in collection '{collection}'"
                )
                console.print("\n[yellow]Use this command to see available documents:[/yellow]")
                console.print(f"  [cyan]ragit show -c {collection}[/cyan]")
                raise typer.Exit(1)

            # Calculate totals
            total_chunks = sum(d["chunk_count"] for d in documents)

            # Confirmation prompt
            if not force:
                console.print(
                    f"\nFound {len(documents)} matching document{'s' if len(documents) != 1 else ''} in collection '{collection}':\n"
                )
                for i, doc in enumerate(documents, 1):
                    filename = Path(doc["source"]).name
                    console.print(
                        f"  {i}. {filename} ({doc['chunk_count']} chunk{'s' if doc['chunk_count'] != 1 else ''})"
                    )

                console.print(
                    f"\nTotal: {total_chunks:,} chunk{'s' if total_chunks != 1 else ''} will be deleted"
                )

                confirmed = Confirm.ask(
                    "\nAre you sure you want to remove these documents?", default=False
                )
                if not confirmed:
                    console.print("\nOperation cancelled.")
                    raise typer.Exit(0)

            # Delete documents
            all_chunk_ids = []
            for doc in documents:
                all_chunk_ids.extend(doc["chunk_ids"])

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task("Removing documents...", total=None)
                deleted_count = vector_store.delete_documents(collection, all_chunk_ids)
                progress.update(task, completed=True)

            # Success message
            console.print(
                f"\n[bold green]✓[/bold green] Removed {len(documents)} document{'s' if len(documents) != 1 else ''} from collection '{collection}'"
            )
            console.print("\nDeleted documents:")
            for doc in documents:
                filename = Path(doc["source"]).name
                console.print(
                    f"  • {filename} ({doc['chunk_count']} chunk{'s' if doc['chunk_count'] != 1 else ''})"
                )
            console.print(
                f"\nTotal: {deleted_count:,} chunk{'s' if deleted_count != 1 else ''} deleted"
            )

    except typer.Exit:
        # Let typer.Exit bubble up without catching
        raise
    except ConnectionError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Make sure Ollama is running:[/yellow] ollama serve")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print("[bold red]Error:[/bold red] Failed to remove")
        console.print(f"{e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def show(
    collection: str | None = typer.Option(
        None, "-c", "--collection", help="Collection to show documents from"
    ),
) -> None:
    """Show all documents in a collection.

    Examples:
        ragit show                      # Show documents in default collection
        ragit show -c work-docs         # Show documents in specific collection
    """
    config = get_config()

    # Determine collection to use
    if not collection:
        collection = get_default_collection()
        if not collection:
            console.print(
                "[bold red]Error:[/bold red] No default collection set and -c not specified"
            )
            console.print("\n[yellow]Options:[/yellow]")
            console.print("  • Set default: [cyan]ragit switch <collection>[/cyan]")
            console.print("  • Specify collection: [cyan]ragit show -c <collection>[/cyan]")
            raise typer.Exit(1)

    try:
        # Create VectorStore instance
        vector_store = VectorStore(
            persist_directory=Path(config["persist_directory"]),
            collection_name=config["collection_name"],
            embedding_model=config["embedding_model"],
            ollama_base_url=config["ollama_base_url"],
        )

        # Check if collection exists
        if not vector_store.collection_exists(collection):
            console.print(f"[bold red]Error:[/bold red] Collection '{collection}' not found")
            console.print("\n[yellow]Available collections:[/yellow]")
            console.print("  [cyan]ragit list[/cyan]")
            raise typer.Exit(1)

        # Get all documents from collection
        documents = vector_store.get_documents(collection)

        if not documents:
            console.print(f"\n[yellow]Collection '{collection}' is empty[/yellow]")
            console.print(
                f"\n[dim]Add documents with:[/dim] [cyan]ragit add <path> -c {collection}[/cyan]"
            )
            return

        # Display documents in table
        from rich.table import Table

        table = Table(
            title=f"Documents in '{collection}'", show_header=True, header_style="bold cyan"
        )
        table.add_column("#", style="dim", width=4, justify="right")
        table.add_column("Document", style="cyan", no_wrap=False)
        table.add_column("Chunks", justify="right", style="green")
        table.add_column("Path", style="dim", no_wrap=False)

        total_chunks = 0
        for i, doc in enumerate(documents, 1):
            source_path = doc["source"]
            filename = Path(source_path).name
            chunk_count = doc["chunk_count"]
            total_chunks += chunk_count

            table.add_row(
                str(i),
                filename,
                str(chunk_count),
                source_path,
            )

        console.print()
        console.print(table)
        console.print()
        console.print(
            f"[dim]Total: {len(documents)} document{'s' if len(documents) != 1 else ''}, "
            f"{total_chunks:,} chunk{'s' if total_chunks != 1 else ''}[/dim]"
        )

    except typer.Exit:
        # Let typer.Exit bubble up without catching
        raise
    except ConnectionError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Make sure Ollama is running:[/yellow] ollama serve")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print("[bold red]Error:[/bold red] Failed to show documents")
        console.print(f"{e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def stats(
    collection: str | None = typer.Option(
        None, "-c", "--collection", help="Collection to show statistics for"
    ),
) -> None:
    """Display detailed statistics for a collection.

    Examples:
        ragit stats                     # Stats for default collection
        ragit stats -c work-docs        # Stats for specific collection
    """
    config = get_config()

    # Determine collection to use
    if not collection:
        collection = get_default_collection()
        if not collection:
            console.print(
                "[bold red]Error:[/bold red] No default collection set and -c not specified"
            )
            console.print("\n[yellow]Options:[/yellow]")
            console.print("  • Set default: [cyan]ragit switch <collection>[/cyan]")
            console.print("  • Specify collection: [cyan]ragit stats -c <collection>[/cyan]")
            raise typer.Exit(1)

    try:
        # Create VectorStore instance
        vector_store = VectorStore(
            persist_directory=Path(config["persist_directory"]),
            collection_name=config["collection_name"],
            embedding_model=config["embedding_model"],
            ollama_base_url=config["ollama_base_url"],
        )

        # Check if collection exists
        if not vector_store.collection_exists(collection):
            console.print(f"[bold red]Error:[/bold red] Collection '{collection}' not found")
            console.print("\n[yellow]Available collections:[/yellow]")
            console.print("  [cyan]ragit list[/cyan]")
            raise typer.Exit(1)

        # Get collection info
        info = vector_store.get_collection_info(collection)
        documents = vector_store.get_documents(collection)

        # Calculate statistics
        doc_count = info["document_count"]
        chunk_count = info["chunk_count"]
        avg_chunks = chunk_count / doc_count if doc_count > 0 else 0

        # Get file type distribution
        file_types: dict[str, int] = {}
        if documents:
            for doc in documents:
                source_path = Path(doc["source"])
                ext = source_path.suffix.lower() or "no extension"
                file_types[ext] = file_types.get(ext, 0) + 1

        # Display statistics
        from rich.panel import Panel
        from rich.table import Table

        # Create main stats display
        console.print()
        console.print(
            Panel.fit(
                f"[bold cyan]{collection}[/bold cyan]",
                title="Collection Statistics",
                border_style="cyan",
            )
        )
        console.print()

        # Basic stats table
        stats_table = Table(show_header=False, box=None, padding=(0, 2))
        stats_table.add_column("Metric", style="dim")
        stats_table.add_column("Value", style="bold cyan")

        stats_table.add_row("Documents", f"{doc_count:,}")
        stats_table.add_row("Chunks", f"{chunk_count:,}")
        stats_table.add_row("Avg chunks/doc", f"{avg_chunks:.1f}")
        stats_table.add_row("", "")
        stats_table.add_row("Embedding model", config["embedding_model"])
        stats_table.add_row("LLM model", config["llm_model"])
        stats_table.add_row("", "")
        stats_table.add_row("Storage location", config["persist_directory"])

        console.print(stats_table)

        # File types distribution (if any documents)
        if file_types:
            console.print()
            console.print("[bold]File Types:[/bold]")
            console.print()

            types_table = Table(show_header=True, box=None, padding=(0, 2))
            types_table.add_column("Type", style="cyan")
            types_table.add_column("Count", justify="right", style="green")
            types_table.add_column("Percentage", justify="right", style="dim")

            for ext, count in sorted(file_types.items()):
                percentage = (count / doc_count) * 100 if doc_count > 0 else 0
                types_table.add_row(ext, str(count), f"{percentage:.1f}%")

            console.print(types_table)

        console.print()

    except typer.Exit:
        # Let typer.Exit bubble up without catching
        raise
    except ConnectionError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Make sure Ollama is running:[/yellow] ollama serve")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print("[bold red]Error:[/bold red] Failed to get statistics")
        console.print(f"{e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def switch(
    collection: str = typer.Argument(..., help="Name of the collection to switch to"),
) -> None:
    """Switch the default collection.

    The default collection is used when no -c flag is specified.

    Examples:
        ragit switch my-collection
        ragit switch work-docs
    """
    # Validate collection name
    is_valid, error_message = validate_collection_name(collection)
    if not is_valid:
        console.print(f"[bold red]Error:[/bold red] {error_message}")
        raise typer.Exit(1)

    config = get_config()

    try:
        # Create a VectorStore instance to access ChromaDB
        vector_store = VectorStore(
            persist_directory=Path(config["persist_directory"]),
            collection_name=config["collection_name"],
            embedding_model=config["embedding_model"],
            ollama_base_url=config["ollama_base_url"],
        )

        # Check if collection exists
        if not vector_store.collection_exists(collection):
            console.print(f"[bold red]Error:[/bold red] Collection '{collection}' does not exist")
            console.print("\n[yellow]Available collections:[/yellow]")
            console.print("  [cyan]ragit list[/cyan]")
            console.print("\n[yellow]To create this collection:[/yellow]")
            console.print(f"  [cyan]ragit create {collection}[/cyan]")
            raise typer.Exit(1)

        # Set as default
        set_default_collection(collection)

        console.print(f"\n[bold green]✓[/bold green] Switched to collection '{collection}'")
        console.print("\nThis collection will be used for all commands unless -c is specified.")
        console.print("\n[bold]Next steps:[/bold]")
        console.print('  • Ask questions:    [cyan]ragit ask "your question"[/cyan]')
        console.print("  • Add documents:    [cyan]ragit add <path>[/cyan]")
        console.print("  • View info:        [cyan]ragit stats[/cyan]")

    except typer.Exit:
        # Let typer.Exit bubble up without catching
        raise
    except ConnectionError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Make sure Ollama is running:[/yellow] ollama serve")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print("[bold red]Error:[/bold red] Failed to switch collection")
        console.print(f"{e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected error:[/bold red] {e}")
        raise typer.Exit(1)


def interactive() -> None:
    """Interactive REPL mode for querying documents.

    Allows users to ask multiple questions in a session.
    """
    console.print(
        Panel.fit(
            "[bold cyan]RAG-CLI Interactive Mode[/bold cyan]\n"
            "Ask questions about your documents. Type 'exit' or 'quit' to exit.",
            border_style="cyan",
        )
    )

    try:
        engine = create_rag_engine()

        # Get stats to show user what's available
        stats = engine.get_stats()
        doc_count = stats["vector_store"]["document_count"]

        if doc_count == 0:
            console.print("\n[yellow]No documents in the system yet.[/yellow]")
            console.print("Use [cyan]ragit add <path>[/cyan] to add documents first.\n")
            raise typer.Exit(0)

        console.print(
            f"\n[dim]Collection: {stats['vector_store']['collection_name']} "
            f"({doc_count} chunks available)[/dim]\n"
        )

        while True:
            try:
                # Get user input
                question = console.input("[bold cyan]>[/bold cyan] ").strip()

                # Check for exit commands
                if question.lower() in ["exit", "quit", "q"]:
                    console.print("\n[dim]Goodbye![/dim]")
                    break

                # Skip empty input
                if not question:
                    continue

                # Process query
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    console=console,
                    transient=True,
                ) as progress:
                    progress.add_task("Thinking...", total=None)
                    answer = engine.query(question, k=4)

                # Display answer with markdown rendering
                markdown = Markdown(answer)
                console.print(
                    Panel(
                        markdown,
                        border_style="green",
                        padding=(0, 1),
                    )
                )
                console.print()  # Empty line for spacing

            except KeyboardInterrupt:
                console.print("\n\n[dim]Goodbye![/dim]")
                break
            except EOFError:
                console.print("\n\n[dim]Goodbye![/dim]")
                break
            except Exception as e:
                console.print(f"\n[bold red]Error:[/bold red] {e}\n")
                continue

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
