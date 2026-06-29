"""Geração de embeddings e indexação vetorial com ChromaDB.

Usa sentence-transformers com modelo multilíngue (intfloat/multilingual-e5-base)
para gerar embeddings dos chunks das atas do COPOM. O modelo E5 espera o prefixo
"query: " para queries e "passage: " para documentos.
"""

import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from src.config import PROCESSED_DIR, DATA_DIR

EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
COLLECTION_NAME = "copom_atas"
CHROMA_DIR = DATA_DIR / "vectorstore"


def get_embedding_function() -> SentenceTransformerEmbeddingFunction:
    return SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
        normalize_embeddings=True,
    )


def get_chroma_client(persist_dir: Path = CHROMA_DIR) -> chromadb.ClientAPI:
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def get_or_create_collection(
    client: chromadb.ClientAPI | None = None,
    persist_dir: Path = CHROMA_DIR,
) -> chromadb.Collection:
    if client is None:
        client = get_chroma_client(persist_dir)
    ef = get_embedding_function()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def load_chunks(chunks_path: Path = PROCESSED_DIR / "chunks.json") -> list[dict]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks não encontrados em {chunks_path}")
    return json.loads(chunks_path.read_text(encoding="utf-8"))


def index_chunks(
    chunks: list[dict] | None = None,
    persist_dir: Path = CHROMA_DIR,
) -> chromadb.Collection:
    """Indexa todos os chunks no ChromaDB. Usa prefixo 'passage: ' para o modelo E5."""
    if chunks is None:
        chunks = load_chunks()

    client = get_chroma_client(persist_dir)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = get_or_create_collection(client, persist_dir)

    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[f"passage: {c['texto']}" for c in batch],
            metadatas=[
                {
                    "nro_reuniao": c["nro_reuniao"],
                    "titulo": c["titulo"],
                    "secao": c["secao"],
                    "char_count": c["char_count"],
                }
                for c in batch
            ],
        )
        print(f"  Indexados {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")

    print(f"\nIndexação concluída: {collection.count()} chunks no ChromaDB")
    return collection


if __name__ == "__main__":
    index_chunks()
