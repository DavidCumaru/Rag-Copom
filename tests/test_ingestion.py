"""Testes para o módulo de ingestão de atas do COPOM."""

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.ingestion import (
    html_to_text,
    parse_ata,
    save_ata,
    fetch_atas_list,
    fetch_ata_detail,
    AtaCopom,
)


# --- Fixtures ---

SAMPLE_HTML = """
<div>
    <h3 class="secao">Evolução recente da inflação</h3>
    <p class="paragrafo">A inflação medida pelo IPCA acumulou alta de 4,50% em
    doze meses, ante 3,75% em igual período do ano anterior.</p>
    <p class="paragrafo">Os preços livres subiram 3,80% no período.</p>
    <h3 class="secao">Cenário macroeconômico</h3>
    <p class="paragrafo">O PIB cresceu 2,9% no trimestre.</p>
</div>
"""

SAMPLE_ATA_DETAIL = {
    "nroReuniao": 270,
    "dataReferencia": "2025-05-07",
    "dataPublicacao": "2025-05-13",
    "titulo": "270ª Reunião - 6-7 maio, 2025",
    "textoAta": SAMPLE_HTML,
    "urlPdfAta": "https://www.bcb.gov.br/content/copom/atascopom/Copom270.pdf",
}

SAMPLE_ATAS_LIST_RESPONSE = {
    "conteudo": [
        {
            "nroReuniao": 270,
            "dataReferencia": "2025-05-07",
            "dataPublicacao": "2025-05-13",
            "titulo": "270ª Reunião - 6-7 maio, 2025",
        },
        {
            "nroReuniao": 269,
            "dataReferencia": "2025-03-19",
            "dataPublicacao": "2025-03-25",
            "titulo": "269ª Reunião - 18-19 março, 2025",
        },
    ]
}


# --- Testes de html_to_text ---

class TestHtmlToText:
    def test_extracts_text_from_paragraphs(self):
        text = html_to_text(SAMPLE_HTML)
        assert "inflação medida pelo IPCA" in text
        assert "preços livres subiram" in text

    def test_preserves_section_headers(self):
        text = html_to_text(SAMPLE_HTML)
        assert "Evolução recente da inflação" in text
        assert "Cenário macroeconômico" in text

    def test_removes_html_tags(self):
        text = html_to_text(SAMPLE_HTML)
        assert "<" not in text
        assert ">" not in text

    def test_handles_empty_html(self):
        assert html_to_text("") == ""

    def test_collapses_excessive_whitespace(self):
        html = "<p>texto    com     espaços</p>"
        text = html_to_text(html)
        assert "  " not in text

    def test_preserves_numeric_data(self):
        text = html_to_text(SAMPLE_HTML)
        assert "4,50%" in text
        assert "3,75%" in text
        assert "2,9%" in text


# --- Testes de parse_ata ---

class TestParseAta:
    def test_returns_ata_copom_object(self):
        ata = parse_ata(SAMPLE_ATA_DETAIL)
        assert isinstance(ata, AtaCopom)

    def test_extracts_meeting_number(self):
        ata = parse_ata(SAMPLE_ATA_DETAIL)
        assert ata.nro_reuniao == 270

    def test_extracts_dates(self):
        ata = parse_ata(SAMPLE_ATA_DETAIL)
        assert ata.data_referencia == "2025-05-07"
        assert ata.data_publicacao == "2025-05-13"

    def test_extracts_clean_text(self):
        ata = parse_ata(SAMPLE_ATA_DETAIL)
        assert "inflação medida pelo IPCA" in ata.texto
        assert "<" not in ata.texto

    def test_extracts_pdf_url(self):
        ata = parse_ata(SAMPLE_ATA_DETAIL)
        assert ata.url_pdf == "https://www.bcb.gov.br/content/copom/atascopom/Copom270.pdf"

    def test_handles_missing_text(self):
        detail = {**SAMPLE_ATA_DETAIL, "textoAta": ""}
        ata = parse_ata(detail)
        assert ata.texto == ""

    def test_handles_missing_pdf_url(self):
        detail = {k: v for k, v in SAMPLE_ATA_DETAIL.items() if k != "urlPdfAta"}
        ata = parse_ata(detail)
        assert ata.url_pdf is None


# --- Testes de save_ata ---

class TestSaveAta:
    def test_saves_json_file(self, tmp_path: Path):
        ata = parse_ata(SAMPLE_ATA_DETAIL)
        filepath = save_ata(ata, output_dir=tmp_path)
        assert filepath.exists()
        assert filepath.name == "ata_270.json"

    def test_saved_file_is_valid_json(self, tmp_path: Path):
        ata = parse_ata(SAMPLE_ATA_DETAIL)
        filepath = save_ata(ata, output_dir=tmp_path)
        data = json.loads(filepath.read_text(encoding="utf-8"))
        assert data["nro_reuniao"] == 270
        assert "inflação" in data["texto"]

    def test_creates_output_directory(self, tmp_path: Path):
        nested_dir = tmp_path / "sub" / "dir"
        ata = parse_ata(SAMPLE_ATA_DETAIL)
        filepath = save_ata(ata, output_dir=nested_dir)
        assert filepath.exists()


# --- Testes de fetch (com mock) ---

class TestFetchAtasList:
    @patch("src.ingestion.requests.get")
    def test_returns_list_of_atas(self, mock_get: MagicMock):
        mock_response = MagicMock()
        mock_response.json.return_value = SAMPLE_ATAS_LIST_RESPONSE
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = fetch_atas_list(quantidade=2)
        assert len(result) == 2
        assert result[0]["nroReuniao"] == 270

    @patch("src.ingestion.requests.get")
    def test_passes_quantidade_param(self, mock_get: MagicMock):
        mock_response = MagicMock()
        mock_response.json.return_value = {"conteudo": []}
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        fetch_atas_list(quantidade=10)
        mock_get.assert_called_once()
        call_kwargs = mock_get.call_args
        assert call_kwargs.kwargs["params"]["quantidade"] == 10


class TestFetchAtaDetail:
    @patch("src.ingestion.requests.get")
    def test_returns_detail_dict(self, mock_get: MagicMock):
        mock_response = MagicMock()
        mock_response.json.return_value = {"conteudo": [SAMPLE_ATA_DETAIL]}
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = fetch_ata_detail(270)
        assert result["nroReuniao"] == 270

    @patch("src.ingestion.requests.get")
    def test_raises_on_empty_response(self, mock_get: MagicMock):
        mock_response = MagicMock()
        mock_response.json.return_value = {"conteudo": []}
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        with pytest.raises(ValueError, match="não encontrada"):
            fetch_ata_detail(999)
