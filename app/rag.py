
# Stage 8: Retrieval-Augmented Generation (RAG)

from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings


# Resolve paths relative to the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_FOLDER = PROJECT_ROOT / "data" / "policies"


def load_chunks(
    folder=POLICY_FOLDER,
    size=800,
    overlap=150,
) -> list[Document]:
    """Load Markdown policy documents and split them into chunks."""

    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size.")

    folder = Path(folder)
    paths = sorted(folder.glob("*.md"))

    if not paths:
        raise FileNotFoundError(
            f"No Markdown policy documents found in: {folder}"
        )

    documents = []
    step = size - overlap

    for path in paths:
        text = path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        for start in range(0, len(text), step):
            end = min(start + size, len(text))

            documents.append(
                Document(
                    page_content=text[start:end],
                    metadata={
                        "source": path.name,
                        "start": start,
                    },
                )
            )

            if end == len(text):
                break

    return documents


@lru_cache(maxsize=3)
def build_vector_store(
    size=800,
    overlap=150,
) -> InMemoryVectorStore:
    """Create and cache an in-memory vector store."""

    documents = load_chunks(
        size=size,
        overlap=overlap,
    )

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_store = InMemoryVectorStore(
        embedding=embeddings
    )

    vector_store.add_documents(documents)

    return vector_store


def retrieve_docs(
    query: str,
    k: int = 4,
    size: int = 800,
    overlap: int = 150,
) -> list[dict]:
    """Retrieve relevant passages with source information."""

    if not query.strip():
        return []

    vector_store = build_vector_store(
        size=size,
        overlap=overlap,
    )

    matches = vector_store.similarity_search(
        query,
        k=k,
    )

    return [
        {
            "source": doc.metadata["source"],
            "start": doc.metadata["start"],
            "text": doc.page_content,
        }
        for doc in matches
    ]


@tool
def search_policies(query: str) -> list[dict]:
    """Search research-policy documents and return cited passages."""

    return retrieve_docs(query=query, k=4)
