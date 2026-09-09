"""CLI de demonstração: prepara o pipeline e abre um loop de perguntas sobre as atas.

Cada etapa (ingestão, chunking, indexação) só roda se ainda não tiver sido feita.
Use --reindex para refazer tudo do zero.
"""

import argparse

from src.chunking import process_all_atas
from src.config import RAW_DIR, PROCESSED_DIR, DEFAULT_NUM_ATAS
from src.embeddings import index_chunks, get_or_create_collection
from src.generation import generate_answer, get_provider
from src.ingestion import ingest_atas
from src.retrieval import DEFAULT_TOP_K

SEPARADOR = "=" * 70


def preparar_pipeline(quantidade: int = DEFAULT_NUM_ATAS, reindex: bool = False) -> None:
    """Executa ingestão, chunking e indexação, pulando as etapas já concluídas."""
    print(SEPARADOR)
    print("Preparando a base de atas do Copom")
    print(SEPARADOR)

    if reindex or not list(RAW_DIR.glob("ata_*.json")):
        print("\n[1/3] Ingestão das atas na API do Banco Central")
        ingest_atas(quantidade)
    else:
        print(f"\n[1/3] Ingestão: {len(list(RAW_DIR.glob('ata_*.json')))} atas já baixadas.")

    chunks_path = PROCESSED_DIR / "chunks.json"
    if reindex or not chunks_path.exists():
        print("\n[2/3] Chunking das atas")
        process_all_atas()
    else:
        print(f"\n[2/3] Chunking: chunks já processados em {chunks_path}.")

    collection = get_or_create_collection()
    if reindex or collection.count() == 0:
        print("\n[3/3] Indexação vetorial no ChromaDB")
        collection = index_chunks()
    else:
        print(f"\n[3/3] Indexação: {collection.count()} chunks já indexados.")


def imprimir_resultado(pergunta: str, top_k: int) -> None:
    """Mostra a resposta gerada e os trechos que a sustentam."""
    resultado = generate_answer(pergunta, top_k=top_k)

    print(f"\n{SEPARADOR}")
    print("RESPOSTA")
    print(SEPARADOR)
    print(resultado.resposta)

    if resultado.fontes:
        print(f"\n{SEPARADOR}")
        print("TRECHOS RECUPERADOS")
        print(SEPARADOR)
        for fonte in resultado.fontes:
            print(f"\n[Ata {fonte.nro_reuniao} | {fonte.secao} | score {fonte.score:.3f}]")
            print(fonte.texto[:300] + ("..." if len(fonte.texto) > 300 else ""))

    print(f"\n{SEPARADOR}")
    print(f"Modelo: {resultado.model} | Contexto suficiente: {resultado.confiavel}")


def loop_interativo(top_k: int) -> None:
    """Lê perguntas do usuário até uma linha vazia ou Ctrl+C."""
    print(f"\n{SEPARADOR}")
    print("Faça uma pergunta sobre as atas do Copom (Enter vazio para sair)")
    print(SEPARADOR)

    while True:
        try:
            pergunta = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAté mais.")
            return

        if not pergunta:
            print("Até mais.")
            return

        # O cliente do Ollama só tenta conectar na primeira geração, então uma
        # falha de LLM aparece aqui e não na checagem de provider do início.
        try:
            imprimir_resultado(pergunta, top_k)
        except Exception as erro:
            print(f"\nFalha ao gerar a resposta: {erro}")
            print("Verifique se o LLM está acessível e tente outra pergunta.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo do RAG sobre as atas do Copom.")
    parser.add_argument(
        "--num-atas",
        type=int,
        default=DEFAULT_NUM_ATAS,
        help="Quantidade de atas a baixar na ingestão.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Quantidade de trechos recuperados por pergunta.",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Refaz ingestão, chunking e indexação mesmo que já existam.",
    )
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Vai direto para as perguntas, assumindo a base já preparada.",
    )
    args = parser.parse_args()

    if not args.skip_pipeline:
        preparar_pipeline(args.num_atas, args.reindex)

    try:
        get_provider()
    except Exception as erro:
        print(f"\nNão foi possível iniciar o LLM: {erro}")
        print("Verifique se o Ollama está rodando (ollama serve) ou defina LLM_PROVIDER.")
        return

    loop_interativo(args.top_k)


if __name__ == "__main__":
    main()
