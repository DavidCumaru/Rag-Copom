"""Testes para o módulo de geração de respostas com citações."""

from unittest.mock import patch

import pytest

from src.generation import (
    build_context,
    format_response_with_citations,
    tem_contexto_suficiente,
    generate_answer,
    get_provider,
    GeneratedAnswer,
    LLMProvider,
    OllamaProvider,
    GroqProvider,
    GeminiProvider,
    RESPOSTA_SEM_CONTEXTO,
    SCORE_MINIMO,
    AVISO_RECENCIA,
    _pergunta_menciona_recencia,
)
from src.retrieval import RetrievalResult


# --- Fixtures ---

SAMPLE_SOURCES = [
    RetrievalResult(
        chunk_id="ata_270_chunk_002",
        texto="O Copom decidiu elevar a taxa básica de juros em 0,50 ponto percentual, "
              "para 14,75% a.a.",
        nro_reuniao=270,
        titulo="270ª Reunião - 6-7 maio, 2025",
        secao="D) Decisão de política monetária",
        score=0.89,
    ),
    RetrievalResult(
        chunk_id="ata_269_chunk_001",
        texto="A inflação medida pelo IPCA acumulou alta de 5,06% em doze meses.",
        nro_reuniao=269,
        titulo="269ª Reunião - 18-19 março, 2025",
        secao="A) Atualização da conjuntura econômica",
        score=0.83,
    ),
]

IRRELEVANT_SOURCES = [
    RetrievalResult(
        chunk_id="ata_268_chunk_007",
        texto="Os membros do Comitê agradeceram a participação dos convidados.",
        nro_reuniao=268,
        titulo="268ª Reunião - 28-29 janeiro, 2025",
        secao="Preâmbulo",
        score=0.61,
    ),
]


class MockProvider(LLMProvider):
    """Provider mock que devolve uma resposta fixa e registra o que recebeu."""

    def __init__(self, response: str = "O Copom elevou a Selic para 14,75% a.a., "
                                       "conforme a ata da 270ª reunião."):
        self.response = response
        self.model = "mock-model"
        self.last_pergunta: str | None = None
        self.last_contexto: str | None = None
        self.call_count = 0

    def generate(self, pergunta: str, contexto: str) -> str:
        self.last_pergunta = pergunta
        self.last_contexto = contexto
        self.call_count += 1
        return self.response


# --- Testes de build_context ---

class TestBuildContext:
    def test_includes_all_sources(self):
        ctx = build_context(SAMPLE_SOURCES)
        assert "14,75%" in ctx
        assert "5,06%" in ctx

    def test_annotates_meeting_number(self):
        ctx = build_context(SAMPLE_SOURCES)
        assert "[Ata 270" in ctx
        assert "[Ata 269" in ctx

    def test_annotates_section(self):
        ctx = build_context(SAMPLE_SOURCES)
        assert "Decisão de política monetária" in ctx

    def test_separates_sources_with_blank_line(self):
        ctx = build_context(SAMPLE_SOURCES)
        assert "\n\n" in ctx

    def test_empty_sources(self):
        assert build_context([]) == ""


# --- Testes de format_response_with_citations ---

class TestFormatResponseWithCitations:
    def test_includes_answer(self):
        resultado = format_response_with_citations("A Selic subiu.", SAMPLE_SOURCES)
        assert "A Selic subiu." in resultado

    def test_includes_citations(self):
        resultado = format_response_with_citations("resposta", SAMPLE_SOURCES)
        assert "Fontes:" in resultado
        assert "[Ata 270, D) Decisão de política monetária]" in resultado
        assert "[Ata 269, A) Atualização da conjuntura econômica]" in resultado

    def test_deduplicates_sources(self):
        duplicadas = [SAMPLE_SOURCES[0], SAMPLE_SOURCES[0]]
        resultado = format_response_with_citations("resposta", duplicadas)
        assert resultado.count("[Ata 270") == 1

    def test_keeps_distinct_sections_of_same_meeting(self):
        mesma_ata = [
            SAMPLE_SOURCES[0],
            RetrievalResult(
                chunk_id="ata_270_chunk_000",
                texto="outro trecho",
                nro_reuniao=270,
                titulo="270ª Reunião - 6-7 maio, 2025",
                secao="B) Cenários e análise de riscos",
                score=0.84,
            ),
        ]
        resultado = format_response_with_citations("resposta", mesma_ata)
        assert resultado.count("[Ata 270") == 2

    def test_no_citation_block_without_sources(self):
        resultado = format_response_with_citations("resposta", [])
        assert "Fontes:" not in resultado


# --- Testes de tem_contexto_suficiente ---

class TestTemContextoSuficiente:
    def test_true_for_relevant_sources(self):
        assert tem_contexto_suficiente(SAMPLE_SOURCES) is True

    def test_false_for_low_scores(self):
        assert tem_contexto_suficiente(IRRELEVANT_SOURCES) is False

    def test_false_for_empty_sources(self):
        assert tem_contexto_suficiente([]) is False

    def test_score_exactly_at_threshold_is_sufficient(self):
        no_limiar = [RetrievalResult(
            chunk_id="c", texto="t", nro_reuniao=270, titulo="t",
            secao="s", score=SCORE_MINIMO,
        )]
        assert tem_contexto_suficiente(no_limiar) is True


# --- Testes de generate_answer (com mock) ---

class TestGenerateAnswer:
    def test_returns_generated_answer(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("Qual a taxa Selic?", provider=provider)
        assert isinstance(resultado, GeneratedAnswer)

    def test_marks_answer_as_reliable(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("Qual a taxa Selic?", provider=provider)
        assert resultado.confiavel is True

    def test_response_contains_citations(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("Qual a taxa Selic?", provider=provider)
        assert "Fontes:" in resultado.resposta
        assert "[Ata 270" in resultado.resposta

    def test_returns_sources(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("juros", provider=provider)
        assert len(resultado.fontes) == 2
        assert all(isinstance(f, RetrievalResult) for f in resultado.fontes)

    def test_passes_question_to_provider(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            generate_answer("taxa Selic", provider=provider)
        assert provider.last_pergunta == "taxa Selic"

    def test_passes_annotated_context_to_provider(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            generate_answer("taxa Selic", provider=provider)
        assert provider.last_contexto is not None
        assert "[Ata 270" in provider.last_contexto
        assert "14,75%" in provider.last_contexto

    def test_forwards_retrieval_params(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES) as mock_search:
            generate_answer("juros", top_k=3, filter_reuniao=270, provider=provider)
        mock_search.assert_called_once_with("juros", top_k=3, filter_reuniao=270)

    def test_carries_model_name(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("pergunta", provider=provider)
        assert resultado.model == "mock-model"

    def test_mock_answer_appears_in_response(self):
        provider = MockProvider("A Selic foi elevada para 14,75%.")
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("Selic", provider=provider)
        assert "14,75%" in resultado.resposta


# --- Testes de recusa (anti-alucinação) ---

class TestSemContextoSuficiente:
    def test_admits_ignorance_when_scores_are_low(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=IRRELEVANT_SOURCES):
            resultado = generate_answer("Qual o PIB da Argentina?", provider=provider)
        assert resultado.confiavel is False
        assert resultado.resposta == RESPOSTA_SEM_CONTEXTO

    def test_does_not_call_llm_when_scores_are_low(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=IRRELEVANT_SOURCES):
            generate_answer("Qual o PIB da Argentina?", provider=provider)
        assert provider.call_count == 0

    def test_admits_ignorance_when_retrieval_is_empty(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=[]):
            resultado = generate_answer("pergunta fora do escopo", provider=provider)
        assert resultado.confiavel is False
        assert resultado.fontes == []

    def test_no_citations_when_unreliable(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=IRRELEVANT_SOURCES):
            resultado = generate_answer("pergunta", provider=provider)
        assert "Fontes:" not in resultado.resposta

    def test_detects_refusal_returned_by_the_llm(self):
        provider = MockProvider("Não encontrei informação suficiente nas atas fornecidas.")
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("pergunta sem resposta nos trechos", provider=provider)
        assert resultado.confiavel is False
        assert resultado.resposta == RESPOSTA_SEM_CONTEXTO
        assert resultado.fontes == []


# --- Testes de deteccao de recencia ---

class TestDeteccaoDeRecencia:
    @pytest.mark.parametrize("pergunta", [
        "Qual foi a última decisão do Copom?",
        "Qual foi a ultima decisao do Copom?",
        "Qual o último corte de juros?",
        "Qual a decisão mais recente sobre a Selic?",
        "Qual a taxa Selic atual?",
        "O que o Copom pensa atualmente sobre a inflação?",
        "O que o Comitê decidiu recentemente?",
        "Como está a economia hoje em dia?",
        "QUAL FOI A ÚLTIMA REUNIÃO?",
    ])
    def test_detects_recency_language(self, pergunta: str):
        assert _pergunta_menciona_recencia(pergunta) is True

    @pytest.mark.parametrize("pergunta", [
        "O que o Copom avalia sobre o mercado de trabalho?",
        "Qual o balanço de riscos para a inflação?",
        "O que diz a atualização da conjuntura econômica?",
        "Como o Copom atualizou suas projeções?",
    ])
    def test_ignores_non_recency_questions(self, pergunta: str):
        assert _pergunta_menciona_recencia(pergunta) is False


class TestRecenciaForcaNaoConfiavel:
    def test_recency_question_is_never_reliable(self):
        provider = MockProvider("Conforme a ata da 279ª reunião, a Selic caiu para 14,25%.")
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("Qual foi a última decisão do Copom?", provider=provider)
        assert resultado.confiavel is False

    def test_recency_answer_carries_warning(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("Qual a taxa Selic atual?", provider=provider)
        assert AVISO_RECENCIA in resultado.resposta

    def test_recency_answer_keeps_sources_and_citations(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer("Qual a decisão mais recente?", provider=provider)
        assert len(resultado.fontes) == 2
        assert "[Ata 270" in resultado.resposta

    def test_explicit_filter_reuniao_restores_reliability(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer(
                "Qual foi a última decisão do Copom?", filter_reuniao=270, provider=provider
            )
        assert resultado.confiavel is True
        assert AVISO_RECENCIA not in resultado.resposta

    def test_non_recency_question_stays_reliable(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=SAMPLE_SOURCES):
            resultado = generate_answer(
                "O que o Copom avalia sobre o mercado de trabalho?", provider=provider
            )
        assert resultado.confiavel is True
        assert AVISO_RECENCIA not in resultado.resposta

    def test_low_score_refusal_takes_precedence(self):
        provider = MockProvider()
        with patch("src.generation.search", return_value=IRRELEVANT_SOURCES):
            resultado = generate_answer("Qual foi a última decisão?", provider=provider)
        assert resultado.confiavel is False
        assert resultado.resposta == RESPOSTA_SEM_CONTEXTO


# --- Testes do factory de providers ---

class TestGetProvider:
    def test_defaults_to_ollama(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        with patch.object(OllamaProvider, "__init__", return_value=None) as mock_init:
            provider = get_provider()
        mock_init.assert_called_once()
        assert isinstance(provider, OllamaProvider)

    def test_reads_llm_provider_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY", "chave-de-teste")
        assert isinstance(get_provider(), GroqProvider)

    def test_explicit_name_overrides_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("LLM_PROVIDER", "ollama")
        monkeypatch.setenv("GEMINI_API_KEY", "chave-de-teste")
        assert isinstance(get_provider("gemini"), GeminiProvider)

    def test_is_case_insensitive(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("GROQ_API_KEY", "chave-de-teste")
        assert isinstance(get_provider("GROQ"), GroqProvider)

    def test_raises_on_unknown_provider(self):
        with pytest.raises(ValueError, match="desconhecido"):
            get_provider("openai")

    def test_groq_requires_api_key(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            GroqProvider()

    def test_gemini_requires_api_key(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            GeminiProvider()
