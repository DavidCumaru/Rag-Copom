"""
Geração de respostas em linguagem natural a partir dos trechos recuperados.

Pipeline: recupera os chunks mais relevantes das atas, monta um contexto anotado
com reunião e seção, e pede ao LLM uma resposta ancorada exclusivamente nesse
contexto. Quando o retrieval não traz material relevante, a recusa acontece antes
de chegar ao modelo, para não abrir espaço a alucinação sobre dado econômico real.
"""

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

import requests

from src.retrieval import search, RetrievalResult

DEFAULT_TOP_K = 5

DEFAULT_LLM_PROVIDER = "ollama"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1"
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_MODEL = "gemini-2.0-flash"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"

# Similaridade de cosseno do E5. Calibrado com 20 perguntas (10 sobre as atas,
# 10 fora do domínio): os casos válidos ficaram entre 0.8386 e 0.8804, os
# inválidos entre 0.7386 e 0.7856. O corte fica na folga entre as duas faixas.
SCORE_MINIMO = 0.82

# "atual" precisa casar como palavra inteira: as atas têm a seção "A) Atualização
# da conjuntura econômica", e perguntas sobre ela não são perguntas de recência.
PALAVRAS_RECENCIA = [
    "última",
    "ultima",
    "últimas",
    "ultimas",
    "último",
    "ultimo",
    "mais recente",
    "mais recentes",
    "atual",
    "atualmente",
    "recentemente",
    "hoje em dia",
]
_PADRAO_RECENCIA = re.compile(
    r"\b(?:" + "|".join(re.escape(termo) for termo in PALAVRAS_RECENCIA) + r")\b",
    re.IGNORECASE,
)

AVISO_RECENCIA = (
    "Aviso: a busca por similaridade semântica não garante retornar a reunião mais "
    "recente, então esta resposta pode se basear em uma ata desatualizada. Se você "
    "sabe o número da reunião, use filter_reuniao para uma resposta determinística."
)

MARCADOR_SEM_CONTEXTO = "não encontrei informação suficiente"
RESPOSTA_SEM_CONTEXTO = (
    "Não encontrei informação suficiente nas atas do Copom para responder a essa pergunta."
)

SYSTEM_PROMPT = f"""Você é um assistente especializado nas atas do Copom (Comitê de Política Monetária do Banco Central do Brasil).

Regras obrigatórias:
1. Responda EXCLUSIVAMENTE com base nos trechos de atas fornecidos. Não use conhecimento próprio sobre economia, juros ou política monetária.
2. Cite a reunião de origem de cada afirmação, no formato "conforme a ata da 270ª reunião".
3. Nunca invente números, datas ou decisões. Se um dado não estiver literalmente nos trechos, não o mencione.
4. Se os trechos não contiverem informação suficiente para responder, responda apenas: "{RESPOSTA_SEM_CONTEXTO}"
5. Responda em português do Brasil, de forma objetiva."""

USER_PROMPT_TEMPLATE = """Trechos das atas do Copom:

{contexto}

Pergunta: {pergunta}

Resposta:"""


@dataclass
class GeneratedAnswer:
    resposta: str
    fontes: list[RetrievalResult]
    confiavel: bool
    model: str


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, pergunta: str, contexto: str) -> str: ...


class OllamaProvider(LLMProvider):
    """Modelo local servido pelo Ollama. Não exige chave de API."""

    def __init__(self, model: str = OLLAMA_MODEL, base_url: str | None = None):
        import ollama

        self.model = model
        self._client = ollama.Client(
            host=base_url or os.getenv("OLLAMA_BASE_URL", OLLAMA_BASE_URL)
        )

    def generate(self, pergunta: str, contexto: str) -> str:
        response = self._client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(contexto=contexto, pergunta=pergunta),
                },
            ],
            options={"temperature": 0.0},
        )
        return response["message"]["content"].strip()


class GroqProvider(LLMProvider):
    """API gratuita da Groq, compatível com o formato da OpenAI. Requer GROQ_API_KEY."""

    def __init__(self, model: str = GROQ_MODEL, api_key: str | None = None):
        self.model = model
        self._api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self._api_key:
            raise ValueError("GROQ_API_KEY não definida no ambiente.")

    def generate(self, pergunta: str, contexto: str) -> str:
        response = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": USER_PROMPT_TEMPLATE.format(
                            contexto=contexto, pergunta=pergunta
                        ),
                    },
                ],
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


class GeminiProvider(LLMProvider):
    """API gratuita do Google Gemini. Requer GEMINI_API_KEY."""

    def __init__(self, model: str = GEMINI_MODEL, api_key: str | None = None):
        self.model = model
        self._api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self._api_key:
            raise ValueError("GEMINI_API_KEY não definida no ambiente.")

    def generate(self, pergunta: str, contexto: str) -> str:
        response = requests.post(
            f"{GEMINI_URL}/{self.model}:generateContent",
            headers={"x-goog-api-key": self._api_key},
            json={
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [
                    {
                        "parts": [
                            {
                                "text": USER_PROMPT_TEMPLATE.format(
                                    contexto=contexto, pergunta=pergunta
                                )
                            }
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0},
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


PROVIDERS: dict[str, type[LLMProvider]] = {
    "ollama": OllamaProvider,
    "groq": GroqProvider,
    "gemini": GeminiProvider,
}


def get_provider(nome: str | None = None) -> LLMProvider:
    """Instancia o provider indicado por LLM_PROVIDER (padrão: Ollama local)."""
    nome = (nome or os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)).lower()
    if nome not in PROVIDERS:
        disponiveis = ", ".join(PROVIDERS)
        raise ValueError(f"Provider '{nome}' desconhecido. Disponíveis: {disponiveis}.")
    return PROVIDERS[nome]()


def build_context(fontes: list[RetrievalResult]) -> str:
    """Monta o contexto anotado com a reunião e a seção de cada trecho."""
    return "\n\n".join(f"[Ata {f.nro_reuniao} — {f.secao}]\n{f.texto}" for f in fontes)


def format_response_with_citations(resposta: str, fontes: list[RetrievalResult]) -> str:
    """Anexa à resposta a lista de atas e seções que sustentam o texto."""
    if not fontes:
        return resposta

    citacoes: list[str] = []
    vistas: set[tuple[int, str]] = set()
    for fonte in fontes:
        chave = (fonte.nro_reuniao, fonte.secao)
        if chave not in vistas:
            vistas.add(chave)
            citacoes.append(f"  - [Ata {fonte.nro_reuniao}, {fonte.secao}]")

    return f"{resposta}\n\nFontes:\n" + "\n".join(citacoes)


def tem_contexto_suficiente(fontes: list[RetrievalResult]) -> bool:
    """Verifica se algum trecho recuperado passa do limiar mínimo de similaridade."""
    return any(fonte.score >= SCORE_MINIMO for fonte in fontes)


def _pergunta_menciona_recencia(query: str) -> bool:
    """Detecta linguagem de recência, que a busca semântica não sabe resolver."""
    return _PADRAO_RECENCIA.search(query) is not None


def generate_answer(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filter_reuniao: int | None = None,
    provider: LLMProvider | None = None,
) -> GeneratedAnswer:
    """Pipeline completo: pergunta → retrieval → LLM → resposta com citações."""
    if provider is None:
        provider = get_provider()

    model = getattr(provider, "model", provider.__class__.__name__)
    fontes = search(query, top_k=top_k, filter_reuniao=filter_reuniao)

    if not tem_contexto_suficiente(fontes):
        return GeneratedAnswer(
            resposta=RESPOSTA_SEM_CONTEXTO,
            fontes=[],
            confiavel=False,
            model=model,
        )

    bruta = provider.generate(query, build_context(fontes))
    confiavel = MARCADOR_SEM_CONTEXTO not in bruta.lower()

    if not confiavel:
        return GeneratedAnswer(
            resposta=RESPOSTA_SEM_CONTEXTO,
            fontes=[],
            confiavel=False,
            model=model,
        )

    resposta = format_response_with_citations(bruta, fontes)

    # Sem filtro de reunião, o retrieval não tem como garantir a ata mais recente:
    # a resposta pode estar certa por acaso, mas a garantia não existe.
    if filter_reuniao is None and _pergunta_menciona_recencia(query):
        return GeneratedAnswer(
            resposta=f"{resposta}\n\n{AVISO_RECENCIA}",
            fontes=fontes,
            confiavel=False,
            model=model,
        )

    return GeneratedAnswer(
        resposta=resposta,
        fontes=fontes,
        confiavel=True,
        model=model,
    )


if __name__ == "__main__":
    import sys

    pergunta = " ".join(sys.argv[1:]) or "Qual foi a última decisão do Copom sobre a taxa Selic?"
    resultado = generate_answer(pergunta)

    print(f"\n{'=' * 60}")
    print(f"Pergunta: {pergunta}")
    print(f"{'=' * 60}\n")
    print(resultado.resposta)
    print(f"\n{'=' * 60}")
    print(f"Modelo: {resultado.model} | Confiável: {resultado.confiavel}")
    for fonte in resultado.fontes:
        print(f"  - Ata {fonte.nro_reuniao} | {fonte.secao} | score {fonte.score:.3f}")
