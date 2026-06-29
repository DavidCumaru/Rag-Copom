"""Testes para os módulos de embeddings e retrieval."""

import json
from pathlib import Path

import pytest
import chromadb

from src.embeddings import (
    get_embedding_function,
    get_or_create_collection,
    index_chunks,
    COLLECTION_NAME,
)
from src.retrieval import search, RetrievalResult


# --- Fixtures ---

SAMPLE_CHUNKS = [
    {
        "chunk_id": "ata_270_chunk_000",
        "nro_reuniao": 270,
        "titulo": "270ª Reunião - 6-7 maio, 2025",
        "secao": "A) Atualização da conjuntura econômica",
        "texto": "A inflação medida pelo IPCA acumulou alta de 4,50% em doze meses. "
                 "Os preços livres subiram 3,80% no período. A inflação de serviços "
                 "segue acima do nível compatível com o cumprimento da meta.",
        "char_count": 200,
    },
    {
        "chunk_id": "ata_270_chunk_001",
        "nro_reuniao": 270,
        "titulo": "270ª Reunião - 6-7 maio, 2025",
        "secao": "B) Cenários e análise de riscos",
        "texto": "O cenário externo mostra-se adverso com choque de tarifas comerciais. "
                 "A política comercial dos Estados Unidos alimenta incertezas sobre a "
                 "economia global, com impactos na taxa de câmbio.",
        "char_count": 195,
    },
    {
        "chunk_id": "ata_270_chunk_002",
        "nro_reuniao": 270,
        "titulo": "270ª Reunião - 6-7 maio, 2025",
        "secao": "D) Decisão de política monetária",
        "texto": "O Copom decidiu elevar a taxa básica de juros em 0,50 ponto percentual, "
                 "para 14,75% a.a. A decisão é compatível com a estratégia de convergência "
                 "da inflação para o redor da meta.",
        "char_count": 190,
    },
    {
        "chunk_id": "ata_269_chunk_000",
        "nro_reuniao": 269,
        "titulo": "269ª Reunião - 18-19 março, 2025",
        "secao": "A) Atualização da conjuntura econômica",
        "texto": "O mercado de trabalho segue aquecido com taxa de desemprego em mínimas "
                 "históricas. Os rendimentos reais médios mantêm tendência de elevação "
                 "acima do crescimento da produtividade.",
        "char_count": 195,
    },
]


@pytest.fixture(scope="module")
def indexed_collection(tmp_path_factory) -> chromadb.Collection:
    """Cria uma collection temporária com chunks de teste indexados."""
    tmp_dir = tmp_path_factory.mktemp("vectorstore")
    collection = index_chunks(SAMPLE_CHUNKS, persist_dir=tmp_dir)
    return collection


# --- Testes de embeddings ---

class TestEmbeddingFunction:
    def test_loads_model(self):
        ef = get_embedding_function()
        assert ef is not None

    def test_generates_embeddings(self):
        ef = get_embedding_function()
        embeddings = ef(["query: Qual foi a decisão sobre juros?"])
        assert len(embeddings) == 1
        assert len(embeddings[0]) > 0


# --- Testes de indexação ---

class TestIndexChunks:
    def test_indexes_all_chunks(self, indexed_collection):
        assert indexed_collection.count() == len(SAMPLE_CHUNKS)

    def test_collection_has_correct_name(self, indexed_collection):
        assert indexed_collection.name == COLLECTION_NAME


# --- Testes de retrieval ---

class TestSearch:
    def test_returns_results(self, indexed_collection):
        results = search("inflação IPCA", top_k=3, collection=indexed_collection)
        assert len(results) > 0
        assert all(isinstance(r, RetrievalResult) for r in results)

    def test_inflation_query_returns_inflation_chunk(self, indexed_collection):
        results = search("inflação IPCA preços", top_k=2, collection=indexed_collection)
        texts = " ".join(r.texto for r in results)
        assert "IPCA" in texts or "inflação" in texts

    def test_interest_rate_query_returns_decision_chunk(self, indexed_collection):
        results = search(
            "decisão taxa de juros Selic", top_k=2, collection=indexed_collection
        )
        texts = " ".join(r.texto for r in results)
        assert "14,75%" in texts or "juros" in texts

    def test_labor_market_query_returns_relevant_chunk(self, indexed_collection):
        results = search(
            "mercado de trabalho emprego", top_k=2, collection=indexed_collection
        )
        texts = " ".join(r.texto for r in results)
        assert "trabalho" in texts or "desemprego" in texts

    def test_results_have_scores(self, indexed_collection):
        results = search("inflação", top_k=3, collection=indexed_collection)
        for r in results:
            assert isinstance(r.score, float)

    def test_results_sorted_by_relevance(self, indexed_collection):
        results = search("inflação", top_k=3, collection=indexed_collection)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_limits_results(self, indexed_collection):
        results = search("economia", top_k=2, collection=indexed_collection)
        assert len(results) <= 2

    def test_results_carry_metadata(self, indexed_collection):
        results = search("juros", top_k=1, collection=indexed_collection)
        r = results[0]
        assert r.nro_reuniao in (269, 270)
        assert r.titulo != ""
        assert r.secao != ""
        assert r.chunk_id != ""

    def test_filter_by_reuniao(self, indexed_collection):
        results = search(
            "economia", top_k=4, collection=indexed_collection, filter_reuniao=269
        )
        for r in results:
            assert r.nro_reuniao == 269
