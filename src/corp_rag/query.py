import argparse
import sys
from dataclasses import dataclass

import httpx
import ollama
from llama_index.core import VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import LLM
from llama_index.core.schema import MetadataMode, NodeWithScore
from qdrant_client import QdrantClient

from corp_rag.config import get_settings
from corp_rag.index import get_qdrant_client, get_vector_store
from corp_rag.llm import describe_ollama_error, get_embed_model, get_llm

PROMPT_TEMPLATE = """Ты — ассистент по корпоративным данным из 1С.
Отвечай на русском языке и только на основе пронумерованных фрагментов ниже.
Если во фрагментах нет ответа, прямо скажи, что данных недостаточно, и ничего не придумывай.
После каждого утверждения указывай номер фрагмента в квадратных скобках, например [2].

Фрагменты:
{context}

Вопрос: {question}
Ответ:"""

NO_RESULTS_ANSWER = "В индексе не нашлось подходящих документов."


class IndexNotFoundError(RuntimeError):
    pass


@dataclass(frozen=True)
class Source:
    title: str
    entity: str
    ref_key: str
    score: float | None


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Source]


def retrieve(
    question: str,
    client: QdrantClient,
    collection: str,
    embed_model: BaseEmbedding,
    top_k: int,
) -> list[NodeWithScore]:
    if not client.collection_exists(collection):
        raise IndexNotFoundError(
            f"Коллекция {collection} не найдена. Сначала запустите: python -m corp_rag.index"
        )
    index = VectorStoreIndex.from_vector_store(
        get_vector_store(client, collection), embed_model=embed_model
    )
    return index.as_retriever(similarity_top_k=top_k).retrieve(question)


def build_prompt(question: str, hits: list[NodeWithScore]) -> str:
    context = "\n\n".join(
        f"[{number}] {hit.node.get_content(metadata_mode=MetadataMode.LLM)}"
        for number, hit in enumerate(hits, start=1)
    )
    return PROMPT_TEMPLATE.format(context=context, question=question)


def answer(
    question: str,
    client: QdrantClient,
    collection: str,
    embed_model: BaseEmbedding,
    llm: LLM,
    top_k: int,
) -> Answer:
    hits = retrieve(question, client, collection, embed_model, top_k)
    if not hits:
        return Answer(text=NO_RESULTS_ANSWER, sources=[])
    response = llm.complete(build_prompt(question, hits))
    sources = [
        Source(
            title=str(hit.node.metadata.get("title", "")),
            entity=str(hit.node.metadata.get("entity", "")),
            ref_key=str(hit.node.metadata.get("ref_key", "")),
            score=hit.score,
        )
        for hit in hits
    ]
    return Answer(text=response.text.strip(), sources=sources)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Вопрос к корпоративным данным")
    parser.add_argument("question", help="Вопрос на естественном языке")
    parser.add_argument("--top-k", type=int, default=None, help="Сколько фрагментов искать")
    args = parser.parse_args(argv)
    question: str = args.question

    settings = get_settings()
    top_k: int = args.top_k or settings.rag_top_k
    client = get_qdrant_client(settings)
    try:
        result = answer(
            question,
            client,
            settings.qdrant_collection,
            get_embed_model(settings),
            get_llm(settings),
            top_k,
        )
    except IndexNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    except (httpx.ConnectError, ollama.ResponseError) as exc:
        message = describe_ollama_error(exc, settings)
        if message is None:
            raise
        print(message, file=sys.stderr)
        return 1
    finally:
        client.close()

    print(result.text)
    if result.sources:
        print("\nИсточники:")
        for number, source in enumerate(result.sources, start=1):
            score = f" ({source.score:.2f})" if source.score is not None else ""
            print(f"[{number}] {source.title}{score}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
