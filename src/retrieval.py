"""Busca por similaridade semântica nos chunks indexados."""

from dataclasses import dataclass
from pathlib import Path

import chromadb

from src.config import DATA_DIR
from src.embeddings import get_or_create_collection, CHROMA_DIR

DEFAULT_TOP_K = 5


@dataclass
class RetrievalResult:
    chunk_id: str
    texto: str
    nro_reuniao: int
    titulo: str
    secao: str
    score: float


def search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    collection: chromadb.Collection | None = None,
    persist_dir: Path = CHROMA_DIR,
    filter_reuniao: int | None = None,
) -> list[RetrievalResult]:
    """Busca os top-k chunks mais relevantes para a query.

    Usa prefixo 'query: ' conforme esperado pelo modelo E5.
    """
    if collection is None:
        collection = get_or_create_collection(persist_dir=persist_dir)

    where = {"nro_reuniao": filter_reuniao} if filter_reuniao else None

    results = collection.query(
        query_texts=[f"query: {query}"],
        n_results=top_k,
        where=where,
    )

    retrieved: list[RetrievalResult] = []
    for i in range(len(results["ids"][0])):
        doc = results["documents"][0][i]
        if doc.startswith("passage: "):
            doc = doc[len("passage: "):]

        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        score = 1 - distance

        retrieved.append(RetrievalResult(
            chunk_id=results["ids"][0][i],
            texto=doc,
            nro_reuniao=meta["nro_reuniao"],
            titulo=meta["titulo"],
            secao=meta["secao"],
            score=score,
        ))

    return retrieved
