"""Ingestão de atas do COPOM via API de dados abertos do Banco Central do Brasil."""

import json
import re
from dataclasses import dataclass, asdict
from html.parser import HTMLParser
from pathlib import Path

import requests

from src.config import BCB_ATAS_LIST_URL, BCB_ATA_DETAIL_URL, RAW_DIR, DEFAULT_NUM_ATAS


@dataclass
class AtaCopom:
    nro_reuniao: int
    data_referencia: str
    data_publicacao: str
    titulo: str
    texto: str
    url_pdf: str | None = None


class _HTMLTextExtractor(HTMLParser):
    """Extrai texto limpo de HTML, preservando quebras de parágrafo."""

    def __init__(self):
        super().__init__()
        self._parts: list[str] = []
        self._current_tag: str = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._current_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag in ("p", "div", "h1", "h2", "h3", "h4", "li", "tr"):
            self._parts.append("\n")
        self._current_tag = ""

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self._parts.append(text)

    def get_text(self) -> str:
        raw = " ".join(self._parts)
        raw = re.sub(r" *\n *", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        raw = re.sub(r" {2,}", " ", raw)
        return raw.strip()


def html_to_text(html: str) -> str:
    """Converte HTML da ata do COPOM em texto limpo."""
    parser = _HTMLTextExtractor()
    parser.feed(html)
    return parser.get_text()


def fetch_atas_list(quantidade: int = DEFAULT_NUM_ATAS) -> list[dict]:
    """Busca a lista de atas disponíveis na API do BCB."""
    response = requests.get(
        BCB_ATAS_LIST_URL,
        params={"quantidade": quantidade},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    return data["conteudo"]


def fetch_ata_detail(nro_reuniao: int) -> dict:
    """Busca os detalhes completos de uma ata específica."""
    response = requests.get(
        BCB_ATA_DETAIL_URL,
        params={"nro_reuniao": nro_reuniao},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    items = data["conteudo"]
    if not items:
        raise ValueError(f"Ata da reunião {nro_reuniao} não encontrada na API.")
    return items[0]


def parse_ata(raw_detail: dict) -> AtaCopom:
    """Converte o JSON da API em um objeto AtaCopom com texto limpo."""
    html_content = raw_detail.get("textoAta", "")
    texto = html_to_text(html_content) if html_content else ""

    return AtaCopom(
        nro_reuniao=raw_detail["nroReuniao"],
        data_referencia=raw_detail["dataReferencia"],
        data_publicacao=raw_detail["dataPublicacao"],
        titulo=raw_detail["titulo"],
        texto=texto,
        url_pdf=raw_detail.get("urlPdfAta"),
    )


def save_ata(ata: AtaCopom, output_dir: Path = RAW_DIR) -> Path:
    """Salva uma ata processada como JSON no diretório de dados."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"ata_{ata.nro_reuniao}.json"
    filepath.write_text(json.dumps(asdict(ata), ensure_ascii=False, indent=2), encoding="utf-8")
    return filepath


def ingest_atas(quantidade: int = DEFAULT_NUM_ATAS, output_dir: Path = RAW_DIR) -> list[AtaCopom]:
    """Pipeline completo: lista atas, baixa detalhes, salva localmente."""
    print(f"Buscando lista das últimas {quantidade} atas do COPOM...")
    atas_list = fetch_atas_list(quantidade)
    print(f"Encontradas {len(atas_list)} atas. Baixando detalhes...")

    atas: list[AtaCopom] = []
    for item in atas_list:
        nro = item["nroReuniao"]
        print(f"  Baixando ata {nro} ({item['titulo']})...")
        detail = fetch_ata_detail(nro)
        ata = parse_ata(detail)
        save_ata(ata, output_dir)
        atas.append(ata)

    print(f"Ingestão concluída. {len(atas)} atas salvas em {output_dir}")
    return atas


if __name__ == "__main__":
    ingest_atas()
