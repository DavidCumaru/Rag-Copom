"""Testes para o módulo de chunking de atas do COPOM."""

import json
from pathlib import Path

import pytest

from src.chunking import (
    split_into_sections,
    split_into_paragraphs,
    merge_paragraphs_into_chunks,
    chunk_ata,
    Chunk,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
)


# --- Fixtures ---

SAMPLE_ATA_TEXT = """A) Atualização da conjuntura econômica
1. O ambiente externo permanece incerto em função da política comercial dos EUA.
2. A inflação medida pelo IPCA acumulou alta de 4,50% em doze meses.
3. Os preços livres subiram 3,80% no período analisado pelo Comitê.
B) Cenários e análise de riscos
4. O cenário prospectivo de inflação segue desafiador em diversas dimensões.
5. As expectativas de inflação para 2026 e 2027 permanecem acima da meta.
C) Discussão sobre a condução da política monetária
6. O Copom passou à discussão da condução da política monetária.
D) Decisão de política monetária
7. O Copom decidiu elevar a taxa básica de juros em 0,50 ponto percentual, para 14,75% a.a."""

SAMPLE_ATA_DATA = {
    "nro_reuniao": 270,
    "titulo": "270ª Reunião - 6-7 maio, 2025",
    "texto": SAMPLE_ATA_TEXT,
}


# --- Testes de split_into_sections ---

class TestSplitIntoSections:
    def test_finds_all_sections(self):
        sections = split_into_sections(SAMPLE_ATA_TEXT)
        names = [s[0] for s in sections]
        assert len(sections) == 4
        assert any("Atualização" in n for n in names)
        assert any("Cenários" in n for n in names)
        assert any("Discussão" in n for n in names)
        assert any("Decisão" in n for n in names)

    def test_section_content_not_empty(self):
        sections = split_into_sections(SAMPLE_ATA_TEXT)
        for name, content in sections:
            assert len(content) > 0, f"Seção '{name}' está vazia"

    def test_no_section_markers_returns_single(self):
        text = "Texto simples sem seções marcadas."
        sections = split_into_sections(text)
        assert len(sections) == 1
        assert sections[0][0] == "Geral"

    def test_sections_dont_overlap(self):
        sections = split_into_sections(SAMPLE_ATA_TEXT)
        all_content = " ".join(content for _, content in sections)
        assert all_content.count("O ambiente externo") == 1
        assert all_content.count("cenário prospectivo") == 1


# --- Testes de split_into_paragraphs ---

class TestSplitIntoParagraphs:
    def test_splits_numbered_paragraphs(self):
        text = "1. Primeiro parágrafo.\n2. Segundo parágrafo.\n3. Terceiro."
        paras = split_into_paragraphs(text)
        assert len(paras) == 3

    def test_preserves_paragraph_numbers(self):
        text = "1. Primeiro parágrafo.\n2. Segundo parágrafo."
        paras = split_into_paragraphs(text)
        assert paras[0].startswith("1.")
        assert paras[1].startswith("2.")

    def test_handles_text_without_numbers(self):
        text = "Texto sem numeração de parágrafos."
        paras = split_into_paragraphs(text)
        assert len(paras) == 1
        assert paras[0] == text

    def test_handles_empty_text(self):
        assert split_into_paragraphs("") == []


# --- Testes de merge_paragraphs_into_chunks ---

class TestMergeParagraphsIntoChunks:
    def test_small_paragraphs_merge_into_one_chunk(self):
        paras = ["Parágrafo curto A.", "Parágrafo curto B.", "Parágrafo curto C."]
        chunks = merge_paragraphs_into_chunks(paras, max_size=500, overlap=50)
        assert len(chunks) == 1

    def test_respects_max_size(self):
        paras = [f"Parágrafo {i}. " + "x" * 200 for i in range(10)]
        chunks = merge_paragraphs_into_chunks(paras, max_size=500, overlap=50)
        for chunk in chunks:
            assert len(chunk) <= 500 or "\n\n" not in chunk

    def test_overlap_repeats_content(self):
        paras = ["A" * 100, "B" * 100, "C" * 100, "D" * 100]
        chunks = merge_paragraphs_into_chunks(paras, max_size=250, overlap=100)
        assert len(chunks) > 1
        if len(chunks) >= 2:
            assert chunks[0][-100:] in chunks[1] or any(
                p in chunks[1] for p in paras if p in chunks[0]
            )

    def test_empty_input_returns_empty(self):
        assert merge_paragraphs_into_chunks([]) == []

    def test_single_large_paragraph_becomes_own_chunk(self):
        paras = ["x" * 2000]
        chunks = merge_paragraphs_into_chunks(paras, max_size=500, overlap=50)
        assert len(chunks) == 1
        assert len(chunks[0]) == 2000


# --- Testes de chunk_ata ---

class TestChunkAta:
    def test_returns_list_of_chunks(self):
        chunks = chunk_ata(SAMPLE_ATA_DATA)
        assert all(isinstance(c, Chunk) for c in chunks)
        assert len(chunks) > 0

    def test_chunk_ids_are_unique(self):
        chunks = chunk_ata(SAMPLE_ATA_DATA)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunks_carry_metadata(self):
        chunks = chunk_ata(SAMPLE_ATA_DATA)
        for chunk in chunks:
            assert chunk.nro_reuniao == 270
            assert "270" in chunk.titulo
            assert chunk.secao != ""
            assert chunk.char_count == len(chunk.texto)

    def test_all_content_preserved(self):
        chunks = chunk_ata(SAMPLE_ATA_DATA)
        all_text = " ".join(c.texto for c in chunks)
        assert "ambiente externo" in all_text
        assert "14,75%" in all_text
        assert "IPCA" in all_text

    def test_chunks_respect_max_size(self):
        chunks = chunk_ata(SAMPLE_ATA_DATA, max_chunk_size=500)
        for chunk in chunks:
            assert chunk.char_count <= 500 or "\n\n" not in chunk.texto

    def test_real_ata_chunking(self):
        """Testa chunking com uma ata real se disponível."""
        ata_path = Path("data/raw/ata_270.json")
        if not ata_path.exists():
            pytest.skip("Ata real não disponível")

        ata_data = json.loads(ata_path.read_text(encoding="utf-8"))
        chunks = chunk_ata(ata_data)

        assert len(chunks) >= 5, "Ata real deveria gerar pelo menos 5 chunks"
        sections = {c.secao for c in chunks}
        assert len(sections) >= 3, "Deveria ter pelo menos 3 seções distintas"
