from collections.abc import Iterator

import pytest
from llama_index.core.llms import MockLLM
from qdrant_client import QdrantClient
from qdrant_client.http import models

from corp_rag.index import IndexingError, rebuild_index
from corp_rag.ingest.onec_documents import INVOICES, build_nodes, node_id
from corp_rag.query import NO_RESULTS_ANSWER, IndexNotFoundError, answer, build_prompt, retrieve
from tests.fakes import HashEmbedding
from tools.mock_1c.data import build_dataset

COLLECTION = "test_corp_rag"


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    client = QdrantClient(location=":memory:")
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def embed() -> HashEmbedding:
    return HashEmbedding()


def test_rebuild_index_is_idempotent(client: QdrantClient, embed: HashEmbedding) -> None:
    nodes = build_nodes(build_dataset())

    assert rebuild_index(nodes, client, COLLECTION, embed) == 89
    rebuild_index(build_nodes(build_dataset()), client, COLLECTION, embed)

    assert client.count(COLLECTION).count == 89


def test_rebuild_index_drops_records_missing_from_new_export(
    client: QdrantClient, embed: HashEmbedding
) -> None:
    dataset = build_dataset()
    rebuild_index(build_nodes(dataset), client, COLLECTION, embed)

    smaller = {entity: rows for entity, rows in dataset.items() if entity != INVOICES}
    rebuild_index(build_nodes(smaller), client, COLLECTION, embed)

    assert client.count(COLLECTION).count == 59


def test_rebuild_index_rejects_empty_input(client: QdrantClient, embed: HashEmbedding) -> None:
    with pytest.raises(IndexingError):
        rebuild_index([], client, COLLECTION, embed)


def _invoice_text(index: int) -> tuple[str, str]:
    invoice = build_dataset()[INVOICES][index]
    target = node_id(INVOICES, invoice["Ref_Key"])
    node = next(n for n in build_nodes(build_dataset()) if n.node_id == target)
    return invoice["Ref_Key"], node.text


def test_retrieves_matching_document_first(client: QdrantClient, embed: HashEmbedding) -> None:
    ref_key, text = _invoice_text(7)
    rebuild_index(build_nodes(build_dataset()), client, COLLECTION, embed)

    hits = retrieve(text, client, COLLECTION, embed, top_k=3)

    assert len(hits) == 3
    assert hits[0].node.metadata["ref_key"] == ref_key
    assert hits[0].score == pytest.approx(1.0)


def test_answer_passes_retrieved_context_and_returns_sources(
    client: QdrantClient, embed: HashEmbedding
) -> None:
    ref_key, text = _invoice_text(3)
    rebuild_index(build_nodes(build_dataset()), client, COLLECTION, embed)

    result = answer(text, client, COLLECTION, embed, MockLLM(), top_k=2)

    title = text.splitlines()[0]
    assert len(result.sources) == 2
    assert result.sources[0].ref_key == ref_key
    assert result.sources[0].entity == INVOICES
    assert result.sources[0].title == title
    assert f"[1] {title}" in result.text


def test_prompt_numbers_fragments_and_hides_internal_metadata(
    client: QdrantClient, embed: HashEmbedding
) -> None:
    rebuild_index(build_nodes(build_dataset()), client, COLLECTION, embed)
    hits = retrieve("договор поставки", client, COLLECTION, embed, top_k=2)

    prompt = build_prompt("договор поставки", hits)

    assert "[1] " in prompt and "[2] " in prompt
    assert "ref_key" not in prompt
    assert "Вопрос: договор поставки" in prompt


def test_missing_collection_raises(client: QdrantClient, embed: HashEmbedding) -> None:
    with pytest.raises(IndexNotFoundError):
        retrieve("что угодно", client, COLLECTION, embed, top_k=3)


def test_no_hits_returns_fallback_answer(client: QdrantClient, embed: HashEmbedding) -> None:
    rebuild_index(build_nodes(build_dataset()), client, COLLECTION, embed)
    client.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter()))

    result = answer("вопрос", client, COLLECTION, embed, MockLLM(), top_k=3)

    assert result.text == NO_RESULTS_ANSWER
    assert result.sources == []
