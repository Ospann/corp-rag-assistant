import logging
import sys
from collections.abc import Sequence

import httpx
import ollama
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from corp_rag.config import Settings, get_settings
from corp_rag.ingest.onec_documents import build_nodes, load_raw
from corp_rag.llm import describe_ollama_error, get_embed_model

logger = logging.getLogger(__name__)


class IndexingError(RuntimeError):
    pass


def get_qdrant_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        api_key = settings.qdrant_api_key.get_secret_value() or None
        return QdrantClient(url=settings.qdrant_url, api_key=api_key)
    settings.qdrant_local_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_local_dir))


def get_vector_store(client: QdrantClient, collection: str) -> QdrantVectorStore:
    return QdrantVectorStore(collection_name=collection, client=client, index_doc_id=False)


def rebuild_index(
    nodes: Sequence[TextNode],
    client: QdrantClient,
    collection: str,
    embed_model: BaseEmbedding,
) -> int:
    if not nodes:
        raise IndexingError("Нет документов для индексации")
    texts = [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes]
    embeddings = embed_model.get_text_embedding_batch(texts)
    for node, embedding in zip(nodes, embeddings, strict=True):
        node.embedding = embedding

    if client.collection_exists(collection):
        client.delete_collection(collection)
    get_vector_store(client, collection).add(list(nodes))
    return len(nodes)


def index_onec(settings: Settings, client: QdrantClient, embed_model: BaseEmbedding) -> int:
    raw_dir = settings.raw_dir / "1c"
    data = load_raw(raw_dir)
    if not data:
        raise IndexingError(
            f"В {raw_dir} нет выгрузки 1С. Сначала запустите: python -m corp_rag.ingest.onec_fetch"
        )
    nodes = build_nodes(data)
    count = rebuild_index(nodes, client, settings.qdrant_collection, embed_model)
    logger.info("Проиндексировано документов: %d -> %s", count, settings.qdrant_collection)
    return count


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    client = get_qdrant_client(settings)
    try:
        index_onec(settings, client, get_embed_model(settings))
    except IndexingError as exc:
        logger.error("%s", exc)
        return 1
    except (httpx.ConnectError, ollama.ResponseError) as exc:
        message = describe_ollama_error(exc, settings)
        if message is None:
            raise
        logger.error("%s", message)
        return 1
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
