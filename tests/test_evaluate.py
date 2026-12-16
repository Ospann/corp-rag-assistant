import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from corp_rag.evaluate import (
    DEFAULT_CASES,
    CaseResult,
    EvalCase,
    EvalError,
    format_report,
    load_cases,
    resolve_expected,
    run_eval,
    score,
    summarize,
)
from corp_rag.index import rebuild_index
from corp_rag.ingest.onec_documents import INVOICES, build_nodes, node_id
from tests.fakes import HashEmbedding
from tools.mock_1c.data import build_dataset

ROOT = Path(__file__).resolve().parent.parent


def _case(case_id: str, *expected: str, question: str = "вопрос") -> EvalCase:
    return EvalCase(id=case_id, category="тест", question=question, expected=expected)


def _result(rank: int | None, recall: float, category: str = "тест") -> CaseResult:
    return CaseResult(
        case_id="c", category=category, question="q", rank=rank, recall=recall, retrieved=[]
    )


def test_bundled_cases_resolve_against_mock_dataset() -> None:
    cases = load_cases(ROOT / DEFAULT_CASES)

    resolved = resolve_expected(cases, build_dataset())

    assert len(cases) >= 25
    assert set(resolved) == {case.id for case in cases}
    assert all(len(resolved[case.id]) == len(set(case.expected)) for case in cases)


def test_resolve_maps_human_keys_to_node_ids() -> None:
    invoice = build_dataset()[INVOICES][7]

    resolved = resolve_expected([_case("a", f"invoice:{invoice['Number']}")], build_dataset())

    assert resolved == {"a": frozenset({node_id(INVOICES, invoice["Ref_Key"])})}


@pytest.mark.parametrize(
    "ref",
    ["invoice:9999-999999", "unknown:x", "без-двоеточия", "counterparty:ООО «Нет такого»"],
)
def test_resolve_rejects_unknown_references(ref: str) -> None:
    with pytest.raises(EvalError):
        resolve_expected([_case("bad", ref)], build_dataset())


def test_load_cases_rejects_duplicate_ids(tmp_path: Path) -> None:
    item = {"id": "x", "category": "c", "question": "q", "expected": ["user:a"]}
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([item, item]), encoding="utf-8")

    with pytest.raises(EvalError, match="x"):
        load_cases(path)


@pytest.mark.parametrize(
    ("expected", "retrieved", "rank", "recall"),
    [
        ({"a"}, ["a", "b", "c"], 1, 1.0),
        ({"a"}, ["b", "c", "a"], 3, 1.0),
        ({"a"}, ["b", "c"], None, 0.0),
        ({"a", "b"}, ["x", "b", "y"], 2, 0.5),
        ({"a", "b", "c", "d"}, ["a", "b"], 1, 1.0),
    ],
)
def test_score(expected: set[str], retrieved: list[str], rank: int | None, recall: float) -> None:
    assert score(frozenset(expected), retrieved) == (rank, recall)


def test_summarize() -> None:
    metrics = summarize([_result(1, 1.0), _result(2, 0.5), _result(None, 0.0), _result(4, 1.0)])

    assert metrics.cases == 4
    assert metrics.hit_at_1 == 0.25
    assert metrics.hit_at_k == 0.75
    assert metrics.mrr == pytest.approx((1 + 0.5 + 0.25) / 4)
    assert metrics.recall_at_k == pytest.approx(2.5 / 4)


def test_report_lists_categories_and_misses() -> None:
    results = [_result(1, 1.0, "номер"), _result(None, 0.0, "город")]

    report = format_report(results, top_k=5)

    assert "номер" in report and "город" in report and "ВСЕГО" in report
    assert "нет в топ-5" in report


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    client = QdrantClient(location=":memory:")
    try:
        yield client
    finally:
        client.close()


def test_run_eval_end_to_end(client: QdrantClient) -> None:
    embed = HashEmbedding()
    dataset = build_dataset()
    nodes = build_nodes(dataset)
    rebuild_index(nodes, client, "eval", embed)
    invoice = dataset[INVOICES][4]
    target = node_id(INVOICES, invoice["Ref_Key"])
    text = next(n.text for n in nodes if n.node_id == target)
    cases = [_case("exact", f"invoice:{invoice['Number']}", question=text)]

    [result] = run_eval(cases, resolve_expected(cases, dataset), client, "eval", embed, top_k=3)

    assert result.rank == 1
    assert result.recall == 1.0
    assert result.retrieved[0] == text.splitlines()[0]
