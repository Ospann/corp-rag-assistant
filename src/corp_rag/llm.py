import argparse
import sys

import httpx
import ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from corp_rag.config import Settings, get_settings


def get_llm(settings: Settings | None = None) -> Ollama:
    settings = settings or get_settings()
    return Ollama(
        model=settings.ollama_llm_model,
        base_url=settings.ollama_base_url,
        request_timeout=settings.ollama_request_timeout,
        thinking=settings.ollama_thinking,
    )


def get_embed_model(settings: Settings | None = None) -> OllamaEmbedding:
    settings = settings or get_settings()
    return OllamaEmbedding(
        model_name=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
        client_kwargs={"timeout": settings.ollama_request_timeout},
    )


def describe_ollama_error(exc: Exception, settings: Settings) -> str | None:
    if isinstance(exc, httpx.ConnectError):
        return (
            f"Не удалось подключиться к Ollama по адресу {settings.ollama_base_url}. "
            "Запустите её: docker compose up -d ollama"
        )
    if isinstance(exc, ollama.ResponseError) and exc.status_code == 404:
        return (
            f"Модель не найдена в Ollama: {exc.error}. "
            f"Загрузите её: ollama pull {settings.ollama_llm_model} && "
            f"ollama pull {settings.ollama_embed_model}"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-проверка Qwen и эмбеддингов через Ollama")
    parser.add_argument("question", help="Вопрос модели")
    args = parser.parse_args(argv)
    question: str = args.question

    settings = get_settings()
    try:
        answer = get_llm(settings).complete(question)
        embedding = get_embed_model(settings).get_text_embedding(question)
    except (httpx.ConnectError, ollama.ResponseError) as exc:
        message = describe_ollama_error(exc, settings)
        if message is None:
            raise
        print(message, file=sys.stderr)
        return 1

    print(answer.text)
    print(f"Размерность эмбеддинга: {len(embedding)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
