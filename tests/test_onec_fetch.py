import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from corp_rag.ingest.onec_fetch import (
    OneCAuthError,
    OneCClient,
    OneCEntityNotFoundError,
    dump_entity,
)
from tools.mock_1c.app import app
from tools.mock_1c.data import CONTRACTS, COUNTERPARTIES, INVOICES, USERS

BASE_URL = "http://testserver/odata/standard.odata"
USERNAME = "test-user"
PASSWORD = "test-password"


@pytest.fixture(autouse=True)
def mock_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_1C_USERNAME", USERNAME)
    monkeypatch.setenv("MOCK_1C_PASSWORD", PASSWORD)


class MockOneC:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self._app_client = TestClient(app, base_url="http://testserver")

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        headers = {}
        if "Authorization" in request.headers:
            headers["Authorization"] = request.headers["Authorization"]
        upstream = self._app_client.get(request.url.raw_path.decode("ascii"), headers=headers)
        return httpx.Response(
            upstream.status_code,
            headers={"Content-Type": upstream.headers.get("Content-Type", "")},
            content=upstream.content,
        )


@pytest.fixture
def mock_1c() -> MockOneC:
    return MockOneC()


def make_client(mock_1c: MockOneC, password: str = PASSWORD, page_size: int = 100) -> OneCClient:
    http = httpx.Client(transport=httpx.MockTransport(mock_1c), auth=(USERNAME, password))
    return OneCClient(base_url=BASE_URL, page_size=page_size, http=http)


def test_fetches_all_entities_with_consistent_refs(mock_1c: MockOneC) -> None:
    with make_client(mock_1c) as client:
        data = {
            entity: list(client.iter_entity(entity))
            for entity in (USERS, COUNTERPARTIES, CONTRACTS, INVOICES)
        }

    assert {entity: len(rows) for entity, rows in data.items()} == {
        USERS: 4,
        COUNTERPARTIES: 25,
        CONTRACTS: 30,
        INVOICES: 30,
    }
    for rows in data.values():
        keys = [row["Ref_Key"] for row in rows]
        assert len(keys) == len(set(keys))

    user_keys = {row["Ref_Key"] for row in data[USERS]}
    counterparty_keys = {row["Ref_Key"] for row in data[COUNTERPARTIES]}
    contracts = {row["Ref_Key"]: row for row in data[CONTRACTS]}

    for contract in contracts.values():
        assert contract["Owner_Key"] in counterparty_keys
        assert contract["Ответственный_Key"] in user_keys
    for invoice in data[INVOICES]:
        contract = contracts[invoice["ДоговорКонтрагента_Key"]]
        assert contract["Owner_Key"] == invoice["Контрагент_Key"]
        assert invoice["Ответственный_Key"] in user_keys
        assert invoice["СуммаДокумента"] == pytest.approx(
            sum(line["Сумма"] for line in invoice["Товары"])
        )


def test_paginates_with_top_and_skip(mock_1c: MockOneC) -> None:
    with make_client(mock_1c, page_size=7) as client:
        rows = list(client.iter_entity(COUNTERPARTIES))

    assert len(rows) == 25
    assert len({row["Ref_Key"] for row in rows}) == 25
    assert [r.url.params["$skip"] for r in mock_1c.requests] == ["0", "7", "14", "21"]
    assert all(r.url.params["$top"] == "7" for r in mock_1c.requests)
    assert all(r.url.params["$format"] == "json" for r in mock_1c.requests)


def test_pagination_stops_on_empty_page_when_total_is_multiple_of_page_size(
    mock_1c: MockOneC,
) -> None:
    with make_client(mock_1c, page_size=5) as client:
        rows = list(client.iter_entity(COUNTERPARTIES))

    assert len(rows) == 25
    assert [r.url.params["$skip"] for r in mock_1c.requests] == ["0", "5", "10", "15", "20", "25"]


def test_cyrillic_entity_name_is_percent_encoded(mock_1c: MockOneC) -> None:
    with make_client(mock_1c, page_size=100) as client:
        rows = list(client.iter_entity(CONTRACTS))

    assert len(rows) == 30
    raw_path = mock_1c.requests[0].url.raw_path.decode("ascii")
    assert raw_path.startswith(
        "/odata/standard.odata/Catalog_%D0%94%D0%BE%D0%B3%D0%BE%D0%B2%D0%BE%D1%80%D1%8B"
    )
    assert "Договоры" not in raw_path


def test_wrong_password_raises_auth_error(mock_1c: MockOneC) -> None:
    with make_client(mock_1c, password="wrong") as client, pytest.raises(OneCAuthError) as exc_info:
        list(client.iter_entity(USERS))

    assert "401" in str(exc_info.value)
    assert "wrong" not in str(exc_info.value)


def test_unknown_entity_raises_not_found(mock_1c: MockOneC) -> None:
    with make_client(mock_1c) as client, pytest.raises(OneCEntityNotFoundError) as exc_info:
        list(client.iter_entity("Catalog_Несуществующий"))

    assert "Catalog_Несуществующий" in str(exc_info.value)


def test_dump_entity_writes_utf8_jsonl(mock_1c: MockOneC, tmp_path: Path) -> None:
    out_dir = tmp_path / "raw" / "1c"
    with make_client(mock_1c, page_size=10) as client:
        count = dump_entity(client, INVOICES, out_dir)

    target = out_dir / f"{INVOICES}.jsonl"
    lines = target.read_text(encoding="utf-8").splitlines()
    assert count == len(lines) == 30
    first = json.loads(lines[0])
    assert "Товары" in first
    assert "\\u04" not in lines[0]
    assert list(out_dir.iterdir()) == [target]


def test_dump_entity_leaves_no_partial_file_on_error(mock_1c: MockOneC, tmp_path: Path) -> None:
    with make_client(mock_1c, password="wrong") as client, pytest.raises(OneCAuthError):
        dump_entity(client, USERS, tmp_path)

    assert list(tmp_path.iterdir()) == []
