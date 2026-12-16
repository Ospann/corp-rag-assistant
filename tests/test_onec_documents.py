import json
from pathlib import Path

from corp_rag.ingest.onec_documents import (
    CONTRACTS,
    COUNTERPARTIES,
    INVOICES,
    USERS,
    build_nodes,
    load_raw,
    node_id,
)
from tools.mock_1c.data import build_dataset


def test_builds_one_node_per_record() -> None:
    nodes = build_nodes(build_dataset())

    counts: dict[str, int] = {}
    for node in nodes:
        counts[node.metadata["entity"]] = counts.get(node.metadata["entity"], 0) + 1
    assert counts == {USERS: 4, COUNTERPARTIES: 25, CONTRACTS: 30, INVOICES: 30}
    assert len({node.node_id for node in nodes}) == len(nodes)


def test_invoice_text_resolves_references() -> None:
    dataset = build_dataset()
    invoice = dataset[INVOICES][0]
    counterparty = next(
        c for c in dataset[COUNTERPARTIES] if c["Ref_Key"] == invoice["Контрагент_Key"]
    )
    contract = next(
        c for c in dataset[CONTRACTS] if c["Ref_Key"] == invoice["ДоговорКонтрагента_Key"]
    )
    user = next(u for u in dataset[USERS] if u["Ref_Key"] == invoice["Ответственный_Key"])

    node = next(
        n for n in build_nodes(dataset) if n.node_id == node_id(INVOICES, invoice["Ref_Key"])
    )

    assert node.text.startswith(f"Счёт на оплату покупателю № {invoice['Number']} от ")
    assert f"Контрагент: {counterparty['Description']}" in node.text
    assert f"Договор: {contract['Description']}" in node.text
    assert f"Ответственный: {user['Description']}" in node.text
    for line in invoice["Товары"]:
        assert line["Номенклатура"] in node.text
    assert "_Key" not in node.text
    assert invoice["Ref_Key"] not in node.text
    assert node.metadata["date"] == invoice["Date"][:10]
    assert node.metadata["title"] == node.text.splitlines()[0]


def test_money_and_dates_are_formatted_for_russian_locale() -> None:
    invoice = {
        "Ref_Key": "inv-1",
        "Number": "0000-000001",
        "Date": "2024-03-05T10:15:00",
        "Posted": True,
        "СуммаДокумента": 1234567.5,
        "Товары": [
            {
                "LineNumber": "1",
                "Номенклатура": "Бумага",
                "Количество": 3.0,
                "Цена": 411522.5,
                "Сумма": 1234567.5,
                "СтавкаНДС": "НДС20",
            },
        ],
    }

    [node] = build_nodes({INVOICES: [invoice]})

    assert "от 05.03.2024" in node.text
    assert "Сумма документа: 1 234 567,50 руб." in node.text
    assert "1. Бумага: 3 × 411 522,50 = 1 234 567,50 руб., НДС 20%" in node.text
    assert "Контрагент: не указан" in node.text


def test_dangling_reference_is_reported_not_leaked() -> None:
    contract = {"Ref_Key": "c-1", "Description": "Договор № 1", "Owner_Key": "missing-ref"}

    [node] = build_nodes({CONTRACTS: [contract]})

    assert "Контрагент: не найден в выгрузке" in node.text
    assert "missing-ref" not in node.text


def test_counterparty_lists_its_contracts() -> None:
    dataset = build_dataset()
    counterparty = dataset[COUNTERPARTIES][0]
    own = [c for c in dataset[CONTRACTS] if c["Owner_Key"] == counterparty["Ref_Key"]]

    node = next(
        n
        for n in build_nodes(dataset)
        if n.node_id == node_id(COUNTERPARTIES, counterparty["Ref_Key"])
    )

    assert own
    for contract in own:
        assert f"- {contract['Description']}" in node.text


def test_load_raw_reads_jsonl_per_entity(tmp_path: Path) -> None:
    rows = [{"Ref_Key": "a", "Description": "Тест"}, {"Ref_Key": "b", "Description": "Ещё"}]
    (tmp_path / f"{USERS}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + "\n", encoding="utf-8"
    )

    assert load_raw(tmp_path) == {USERS: rows}
    assert load_raw(tmp_path / "missing") == {}
