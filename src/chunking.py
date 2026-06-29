"""Chunking de atas do COPOM com estratégia baseada na estrutura do documento.

Estratégia: divide primeiro por seções (A, B, C, D...), depois subdivide seções
grandes em chunks menores quebrando entre parágrafos numerados. Nunca corta no
meio de um parágrafo. Cada chunk carrega metadados da ata de origem e seção.
"""

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from src.config import RAW_DIR, PROCESSED_DIR

SECTION_PATTERN = re.compile(r"^([A-Z]\))\s+(.+)$", re.MULTILINE)
PARAGRAPH_PATTERN = re.compile(r"^(\d+)\.\s+", re.MULTILINE)

DEFAULT_CHUNK_SIZE = 1500
DEFAULT_CHUNK_OVERLAP = 200


@dataclass
class Chunk:
    chunk_id: str
    nro_reuniao: int
    titulo: str
    secao: str
    texto: str
    char_count: int


def split_into_sections(texto: str) -> list[tuple[str, str]]:
    """Divide o texto da ata em seções baseado nos marcadores A), B), C), D)."""
    matches = list(SECTION_PATTERN.finditer(texto))

    if not matches:
        return [("Geral", texto.strip())]

    sections: list[tuple[str, str]] = []

    preamble = texto[: matches[0].start()].strip()
    if preamble:
        sections.append(("Preâmbulo", preamble))

    for i, match in enumerate(matches):
        section_name = f"{match.group(1)} {match.group(2)}"
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(texto)
        content = texto[start:end].strip()
        if content:
            sections.append((section_name, content))

    return sections


def split_into_paragraphs(texto: str) -> list[str]:
    """Divide texto em parágrafos numerados, preservando parágrafos inteiros."""
    matches = list(PARAGRAPH_PATTERN.finditer(texto))

    if not matches:
        stripped = texto.strip()
        return [stripped] if stripped else []

    paragraphs: list[str] = []

    preamble = texto[: matches[0].start()].strip()
    if preamble:
        paragraphs.append(preamble)

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(texto)
        paragraphs.append(texto[start:end].strip())

    return paragraphs


def merge_paragraphs_into_chunks(
    paragraphs: list[str],
    max_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Agrupa parágrafos em chunks respeitando o tamanho máximo e overlap."""
    if not paragraphs:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_size = 0

    for para in paragraphs:
        para_size = len(para)

        if para_size > max_size:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_size = 0
            chunks.append(para)
            continue

        if current_size + para_size + 2 > max_size and current_parts:
            chunks.append("\n\n".join(current_parts))

            overlap_parts: list[str] = []
            overlap_size = 0
            for p in reversed(current_parts):
                if overlap_size + len(p) > overlap:
                    break
                overlap_parts.insert(0, p)
                overlap_size += len(p)

            current_parts = overlap_parts
            current_size = sum(len(p) for p in current_parts)

        current_parts.append(para)
        current_size += para_size + 2

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def chunk_ata(
    ata_data: dict,
    max_chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Pipeline completo: ata → seções → parágrafos → chunks com metadados."""
    nro = ata_data["nro_reuniao"]
    titulo = ata_data["titulo"]
    texto = ata_data["texto"]

    sections = split_into_sections(texto)
    chunks: list[Chunk] = []
    chunk_idx = 0

    for section_name, section_text in sections:
        paragraphs = split_into_paragraphs(section_text)
        merged = merge_paragraphs_into_chunks(paragraphs, max_chunk_size, chunk_overlap)

        for text in merged:
            chunks.append(Chunk(
                chunk_id=f"ata_{nro}_chunk_{chunk_idx:03d}",
                nro_reuniao=nro,
                titulo=titulo,
                secao=section_name,
                texto=text,
                char_count=len(text),
            ))
            chunk_idx += 1

    return chunks


def process_all_atas(
    input_dir: Path = RAW_DIR,
    output_dir: Path = PROCESSED_DIR,
    max_chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Processa todas as atas em raw/ e salva chunks em processed/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_chunks: list[Chunk] = []

    ata_files = sorted(input_dir.glob("ata_*.json"))
    if not ata_files:
        raise FileNotFoundError(f"Nenhuma ata encontrada em {input_dir}")

    for filepath in ata_files:
        ata_data = json.loads(filepath.read_text(encoding="utf-8"))
        chunks = chunk_ata(ata_data, max_chunk_size, chunk_overlap)
        all_chunks.extend(chunks)
        print(f"  Ata {ata_data['nro_reuniao']}: {len(chunks)} chunks")

    output_path = output_dir / "chunks.json"
    output_path.write_text(
        json.dumps([asdict(c) for c in all_chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nTotal: {len(all_chunks)} chunks salvos em {output_path}")
    return all_chunks


if __name__ == "__main__":
    process_all_atas()
