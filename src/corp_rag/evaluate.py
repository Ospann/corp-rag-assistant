import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import ollama
from llama_index.core.base.embeddings.base import BaseEmbedding
from qdrant_client import QdrantClient

from corp_rag.config import get_settings
from corp_rag.index import get_qdrant_client
from corp_rag.ingest.onec_documents import (
    CONTRACTS,
    COUNTERPARTIES,
    INVOICES,
    USERS,
    JsonObject,
    load_raw,
    node_id,
)
from corp_rag.llm import describe_ollama_error, get_embed_model
from corp_rag.query import IndexNotFoundError, retrieve

DEFAULT_CASES = Path("eval/retrieval_1c.json")

KIND_FIELDS: dict[str, tuple[str, str]] = {
    "invoice": (INVOICES, "Number"),
    "contract": (CONTRACTS, "Номер"),
    "counterparty": (COUNTERPARTIES, "Description"),
    "user": (USERS, "Description"),
}


class EvalError(RuntimeError):
    pass


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    expected: tuple[str, ...]


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    category: str
    question: str
    rank: int | None
    recall: float
    retrieved: list[str]


@dataclass(frozen=True)
class Metrics:
    cases: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    recall_at_k: float


def load_cases(path: Path) -> list[EvalCase]:
    raw: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    cases = [
        EvalCase(
            id=item["id"],
            category=item["category"],
            question=item["question"],
            expected=tuple(item["expected"]),
        )
        for item in raw
    ]
    ids = [case.id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise EvalError(f"Повторяющиеся id кейсов: {', '.join(duplicates)}")
    return cases


def resolve_expected(
    cases: Sequence[EvalCase], data: Mapping[str, list[JsonObject]]
) -> dict[str, frozenset[str]]:
    resolved: dict[str, frozenset[str]] = {}
    for case in cases:
        if not case.expected:
            raise EvalError(f"{case.id}: пустой список expected")
        resolved[case.id] = frozenset(_resolve_ref(case.id, ref, data) for ref in case.expected)
    return resolved


def _resolve_ref(case_id: str, ref: str, data: Mapping[str, list[JsonObject]]) -> str:
    kind, sep, value = ref.partition(":")
    if not sep or kind not in KIND_FIELDS:
        raise EvalError(
            f"{case_id}: неверная ссылка {ref!r}, ожидается <{'|'.join(KIND_FIELDS)}>:<значение>"
        )
    entity, field = KIND_FIELDS[kind]
    matches = [record for record in data.get(entity, []) if record.get(field) == value]
    if len(matches) != 1:
        raise EvalError(f"{case_id}: {ref!r} найдено записей: {len(matches)}, нужна ровно одна")
    return node_id(entity, matches[0]["Ref_Key"])


def score(expected: frozenset[str], retrieved: Sequence[str]) -> tuple[int | None, float]:
    rank = next((i for i, item in enumerate(retrieved, start=1) if item in expected), None)
    found = len(expected.intersection(retrieved))
    achievable = min(len(expected), len(retrieved)) or 1
    return rank, found / achievable


def run_eval(
    cases: Sequence[EvalCase],
    expected: Mapping[str, frozenset[str]],
    client: QdrantClient,
    collection: str,
    embed_model: BaseEmbedding,
    top_k: int,
) -> list[CaseResult]:
    results: list[CaseResult] = []
    for case in cases:
        hits = retrieve(case.question, client, collection, embed_model, top_k)
        rank, recall = score(expected[case.id], [hit.node.node_id for hit in hits])
        results.append(
            CaseResult(
                case_id=case.id,
                category=case.category,
                question=case.question,
                rank=rank,
                recall=recall,
                retrieved=[str(hit.node.metadata.get("title", "")) for hit in hits],
            )
        )
    return results


def summarize(results: Sequence[CaseResult]) -> Metrics:
    count = len(results)
    if count == 0:
        return Metrics(cases=0, hit_at_1=0.0, hit_at_k=0.0, mrr=0.0, recall_at_k=0.0)
    return Metrics(
        cases=count,
        hit_at_1=sum(r.rank == 1 for r in results) / count,
        hit_at_k=sum(r.rank is not None for r in results) / count,
        mrr=sum(1 / r.rank for r in results if r.rank is not None) / count,
        recall_at_k=sum(r.recall for r in results) / count,
    )


def format_report(results: Sequence[CaseResult], top_k: int) -> str:
    header = (
        f"{'Категория':<16} {'N':>3} {'hit@1':>6} {f'hit@{top_k}':>6} "
        f"{'MRR':>6} {f'recall@{top_k}':>9}"
    )
    lines = [header, "-" * len(header)]
    categories = sorted({r.category for r in results})
    for category in [*categories, "ВСЕГО"]:
        group = results if category == "ВСЕГО" else [r for r in results if r.category == category]
        m = summarize(group)
        if category == "ВСЕГО":
            lines.append("-" * len(header))
        lines.append(
            f"{category:<16} {m.cases:>3} {m.hit_at_1:>6.2f} {m.hit_at_k:>6.2f} "
            f"{m.mrr:>6.2f} {m.recall_at_k:>9.2f}"
        )

    misses = [r for r in results if r.rank != 1]
    if misses:
        lines.append("")
        lines.append("Кейсы, где нужный документ не на первом месте:")
        for r in misses:
            place = f"место {r.rank}" if r.rank else f"нет в топ-{top_k}"
            lines.append(f"- {r.case_id} ({place}, recall {r.recall:.2f}): {r.question}")
            lines.extend(f"    {i}. {title}" for i, title in enumerate(r.retrieved[:3], start=1))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Оценка качества поиска по тестовым вопросам")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="JSON с кейсами")
    parser.add_argument("--top-k", type=int, default=None, help="Сколько документов искать")
    parser.add_argument("--output", type=Path, default=None, help="Сохранить результаты в JSON")
    args = parser.parse_args(argv)

    settings = get_settings()
    top_k: int = args.top_k or settings.rag_top_k
    try:
        cases = load_cases(args.cases)
        expected = resolve_expected(cases, load_raw(settings.raw_dir / "1c"))
    except EvalError as exc:
        print(exc, file=sys.stderr)
        return 1

    client = get_qdrant_client(settings)
    try:
        results = run_eval(
            cases, expected, client, settings.qdrant_collection, get_embed_model(settings), top_k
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

    print(format_report(results, top_k))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "top_k": top_k,
            "embed_model": settings.ollama_embed_model,
            "metrics": asdict(summarize(results)),
            "results": [asdict(r) for r in results],
        }
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
