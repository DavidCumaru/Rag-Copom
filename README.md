# Rag-Copom

RAG (Retrieval-Augmented Generation) sobre as atas do **Copom** — o Comitê de Política Monetária do Banco Central do Brasil.

Você pergunta em linguagem natural sobre juros, inflação ou cenário econômico; o sistema recupera os trechos relevantes das atas oficiais e um LLM formula a resposta **citando a reunião de origem de cada afirmação**. Quando as atas não sustentam a resposta, o sistema diz que não sabe em vez de inventar — é conteúdo sobre política monetária real, e alucinar um número aqui é pior do que não responder.

## Como funciona

| Etapa | Módulo | O que faz |
| --- | --- | --- |
| Ingestão | [`src/ingestion.py`](src/ingestion.py) | Baixa as atas pela API de dados abertos do BCB e converte o HTML em texto limpo |
| Chunking | [`src/chunking.py`](src/chunking.py) | Divide por seções (`A)`, `B)`, `C)`...) e parágrafos numerados, sem cortar parágrafo ao meio |
| Embeddings | [`src/embeddings.py`](src/embeddings.py) | Gera vetores com `intfloat/multilingual-e5-base` e indexa no ChromaDB |
| Retrieval | [`src/retrieval.py`](src/retrieval.py) | Busca semântica top-k, com filtro opcional por reunião |
| Geração | [`src/generation.py`](src/generation.py) | Monta o contexto anotado, chama o LLM e devolve a resposta com citações |

## Instalação

```bash
pip install -r requirements.txt
```

Para usar o LLM local (padrão), instale o [Ollama](https://ollama.com) e baixe o modelo:

```bash
ollama pull llama3.1
```

## Uso

```bash
python demo.py
```

O comando prepara a base (ingestão → chunking → indexação, pulando o que já estiver pronto) e abre um loop de perguntas. Use `--reindex` para refazer tudo, `--num-atas` para mudar quantas atas baixar e `--top-k` para ajustar quantos trechos alimentam o modelo.

Pergunta fora do domínio das atas — o corte por similaridade barra antes de chegar ao LLM:

```
> Qual a capital da França?

======================================================================
RESPOSTA
======================================================================
Não encontrei informação suficiente nas atas do Copom para responder a essa pergunta.

======================================================================
Modelo: llama3.1 | Contexto suficiente: False
```

Pergunta dentro do domínio, com os trechos que o retrieval recupera de fato:

```
> Qual foi a decisão do Copom sobre a taxa Selic?

======================================================================
TRECHOS RECUPERADOS
======================================================================

[Ata 264 | C) Discussão sobre a condução da política monetária | score 0.871]
23. O Comitê optou unanimemente pela manutenção da taxa Selic em 10,50%...

[Ata 266 | C) Discussão sobre a condução da política monetária | score 0.869]
19. O Comitê avaliou que o cenário, marcado por resiliência na atividade...
```

A resposta em linguagem natural sobre esses trechos exige um LLM configurado (Ollama ou chave de API).

Também dá para perguntar direto pelo módulo:

```bash
python -m src.generation "O que a ata diz sobre o mercado de trabalho?"
```

## Configuração

O provider padrão é o Ollama local, que não exige chave de API. Para usar uma API gratuita, defina `LLM_PROVIDER`:

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | Provider do LLM: `ollama`, `groq` ou `gemini` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Endereço do servidor Ollama |
| `GROQ_API_KEY` | — | Obrigatória quando `LLM_PROVIDER=groq` |
| `GEMINI_API_KEY` | — | Obrigatória quando `LLM_PROVIDER=gemini` |

```bash
export LLM_PROVIDER=groq
export GROQ_API_KEY=sua-chave
python demo.py
```

## Como as alucinações são contidas

1. **Corte por similaridade** — se nenhum trecho recuperado atinge o limiar (`SCORE_MINIMO`), o LLM nem chega a ser chamado: a resposta é uma recusa explícita.
2. **Prompt restritivo** — o modelo é instruído a responder só com base nos trechos, citar a reunião de cada afirmação e nunca mencionar dado que não esteja literalmente no contexto.
3. **Verificação da saída** — se o modelo sinaliza que não encontrou informação suficiente, a resposta é normalizada e marcada como não confiável.
4. **Guarda de recência** — perguntas com linguagem temporal ("última", "mais recente", "atual") sem `filter_reuniao` saem sempre com `confiavel=False` e um aviso anexado, porque a busca semântica não garante trazer a reunião mais nova. Ver [Limitações conhecidas](#limitações-conhecidas).

O campo `confiavel` do `GeneratedAnswer` indica se a resposta foi sustentada por contexto suficiente.

O `SCORE_MINIMO` foi calibrado com 20 perguntas — 10 respondíveis pelas atas, 10 fora do domínio. Os casos válidos ficaram entre 0.8386 e 0.8804; os inválidos, entre 0.7386 e 0.7856. O corte em 0.82 cai na folga entre as duas faixas e separa as 20 corretamente.

## Limitações conhecidas

**A busca não entende recência nem ordem temporal.** O retrieval é similaridade semântica pura: compara o significado da pergunta com o dos trechos, sem qualquer noção de qual ata é mais recente. Como as atas discutem os mesmos temas com fraseado quase idêntico reunião após reunião, uma ata antiga pode vencer uma atual por uma diferença de score irrelevante.

Caso real, com as 20 atas indexadas (reuniões 261 a 280) e `llama3.1` via Ollama:

```
> Qual foi a última decisão do Copom?

Conforme a ata da 279ª reunião, a última decisão do Copom foi reduzir
a taxa básica de juros para 14,25% a.a.

Aviso: a busca por similaridade semântica não garante retornar a reunião
mais recente, então esta resposta pode se basear em uma ata desatualizada.
Se você sabe o número da reunião, use filter_reuniao para uma resposta
determinística.

confiavel=False
```

A decisão mais recente é a da **280ª reunião, que reduziu a Selic para 14,00%**. O retrieval devolveu as atas 277, 278 e 279 — com scores separados por menos de 0.001 — e a 280 ficou de fora.

O detalhe importante é *como* a resposta erra. Cada fato isolado está correto: a ata 279 realmente decidiu 14,25%, e a citação aponta para a fonte certa. O que o modelo inventou foi a **relação de recência** — ele viu os números 277, 278 e 279, deduziu que 279 era o mais recente e afirmou "a última decisão foi". Os trechos enviados não contêm data nem ordenação; essa conclusão não estava no contexto.

As três camadas anti-alucinação não pegam esse caso, porque nenhuma delas verifica relações entre trechos: o score é alto, nenhum dado foi inventado, e o modelo não sinalizou desconhecimento.

**Por isso existe uma quarta camada, específica para recência.** Quando a pergunta contém linguagem temporal — "última", "mais recente", "atual", "atualmente", "recentemente", "hoje em dia" — e nenhum `filter_reuniao` foi informado, o sistema força `confiavel=False` e anexa o aviso acima à resposta. Isso vale **mesmo quando a resposta está correta**: a garantia não existe pergunta a pergunta, então a flag reflete a ausência de garantia, não o acerto pontual.

Consumidores da API devem tratar `confiavel=False` como "não use isto para decidir nada sem conferir a fonte". A resposta e as citações continuam disponíveis — o que muda é a promessa.

O mesmo problema de fundo vale para a pergunta genérica *"Qual foi a decisão do Copom sobre a taxa Selic?"*, cujo trecho mais relevante é a **Ata 264, com a Selic em 10,50%** (julho de 2024). Essa não contém palavra de recência, então não dispara a quarta camada — a heurística cobre a linguagem temporal explícita, não toda pergunta cuja resposta útil seria a mais recente.

Como contornar hoje: usar o parâmetro `filter_reuniao` de `search()`/`generate_answer()` para fixar a reunião de interesse, o que também restaura `confiavel=True`. Uma solução mais completa exigiria ordenar por data, injetar a data da reunião no contexto ou extrair a intenção temporal da pergunta — todas fora do escopo atual.

## Testes

```bash
pytest tests/ -v
```

Os testes de geração mockam a chamada ao LLM e o retrieval, então não exigem o Ollama rodando nem uma base indexada. O CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) roda a suíte em Python 3.11 e 3.12.

## Roadmap

- [x] Ingestão das atas via API do BCB
- [x] Chunking por seção e parágrafo
- [x] Embeddings multilíngues e indexação vetorial
- [x] Busca semântica com filtro por reunião
- [x] Geração de respostas com citação das fontes
- [ ] Avaliação da qualidade das respostas (métricas de fidelidade ao contexto)
- [ ] Memória de conversa para perguntas de acompanhamento
- [ ] Interface web
