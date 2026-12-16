import json
import logging
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from llama_index.core.schema import TextNode

logger = logging.getLogger(__name__)

JsonObject = dict[str, Any]

USERS = "Catalog_Пользователи"
COUNTERPARTIES = "Catalog_Контрагенты"
CONTRACTS = "Catalog_ДоговорыКонтрагентов"
INVOICES = "Document_СчетНаОплатуПокупателю"

EMPTY_REF = "00000000-0000-0000-0000-000000000000"
SOURCE = "1c"

_NODE_NAMESPACE = uuid.UUID("0b7d6a8e-4f0e-4c1a-9d1c-1c0da7a00001")
_HIDDEN_METADATA = ["source", "entity", "ref_key", "date"]

_CONTRACT_KINDS = {
    "СПокупателем": "с покупателем",
    "СПоставщиком": "с поставщиком",
}
_LEGAL_TYPES = {
    "ЮридическоеЛицо": "юридическое лицо",
    "ФизическоеЛицо": "физическое лицо",
}
_VAT_RATES = {
    "НДС20": "НДС 20%",
    "НДС10": "НДС 10%",
    "НДС0": "НДС 0%",
    "БезНДС": "без НДС",
}


def load_raw(raw_dir: Path) -> dict[str, list[JsonObject]]:
    data: dict[str, list[JsonObject]] = {}
    for path in sorted(raw_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            data[path.stem] = [json.loads(line) for line in fh if line.strip()]
    return data


def node_id(entity: str, ref_key: str) -> str:
    return str(uuid.uuid5(_NODE_NAMESPACE, f"{entity}:{ref_key}"))


def build_nodes(data: Mapping[str, list[JsonObject]]) -> list[TextNode]:
    users = _by_ref(data.get(USERS, []))
    counterparties = _by_ref(data.get(COUNTERPARTIES, []))
    contracts = _by_ref(data.get(CONTRACTS, []))

    contracts_by_owner: dict[str, list[JsonObject]] = {}
    for contract in contracts.values():
        contracts_by_owner.setdefault(contract.get("Owner_Key", ""), []).append(contract)

    nodes: list[TextNode] = []
    for user in users.values():
        nodes.append(_make_node(USERS, user, _user_text(user)))
    for counterparty in counterparties.values():
        text = _counterparty_text(counterparty, contracts_by_owner.get(counterparty["Ref_Key"], []))
        nodes.append(_make_node(COUNTERPARTIES, counterparty, text))
    for contract in contracts.values():
        text = _contract_text(contract, counterparties, users)
        nodes.append(_make_node(CONTRACTS, contract, text, date=contract.get("Дата")))
    for invoice in data.get(INVOICES, []):
        text = _invoice_text(invoice, counterparties, contracts, users)
        nodes.append(_make_node(INVOICES, invoice, text, date=invoice.get("Date")))

    skipped = set(data) - {USERS, COUNTERPARTIES, CONTRACTS, INVOICES}
    for entity in sorted(skipped):
        logger.warning("1С: нет шаблона документа для %s, сущность пропущена", entity)
    return nodes


def _by_ref(records: Iterable[JsonObject]) -> dict[str, JsonObject]:
    return {record["Ref_Key"]: record for record in records}


def _make_node(entity: str, record: JsonObject, text: str, date: str | None = None) -> TextNode:
    ref_key: str = record["Ref_Key"]
    metadata: dict[str, Any] = {
        "source": SOURCE,
        "entity": entity,
        "ref_key": ref_key,
        "title": text.splitlines()[0],
    }
    if date:
        metadata["date"] = date[:10]
    return TextNode(
        id_=node_id(entity, ref_key),
        text=text,
        metadata=metadata,
        excluded_embed_metadata_keys=[*_HIDDEN_METADATA, "title"],
        excluded_llm_metadata_keys=[*_HIDDEN_METADATA, "title"],
    )


def _user_text(user: JsonObject) -> str:
    lines = [f"Пользователь 1С: {user.get('Description', '')}"]
    if user.get("Роль"):
        lines.append(f"Роль: {user['Роль']}")
    return "\n".join(lines)


def _counterparty_text(counterparty: JsonObject, contracts: list[JsonObject]) -> str:
    lines = [f"Контрагент: {counterparty.get('Description', '')}"]
    if counterparty.get("НаименованиеПолное"):
        lines.append(f"Полное наименование: {counterparty['НаименованиеПолное']}")
    legal_type = counterparty.get("ЮридическоеФизическоеЛицо")
    if legal_type:
        lines.append(f"Тип: {_LEGAL_TYPES.get(legal_type, legal_type)}")
    if counterparty.get("ИНН"):
        lines.append(f"ИНН: {counterparty['ИНН']}")
    if counterparty.get("КПП"):
        lines.append(f"КПП: {counterparty['КПП']}")
    if counterparty.get("ЮридическийАдрес"):
        lines.append(f"Юридический адрес: {counterparty['ЮридическийАдрес']}")
    if contracts:
        lines.append("Договоры:")
        lines.extend(f"- {contract.get('Description', '')}" for contract in contracts)
    return "\n".join(lines)


def _contract_text(
    contract: JsonObject,
    counterparties: Mapping[str, JsonObject],
    users: Mapping[str, JsonObject],
) -> str:
    lines = [str(contract.get("Description", "Договор"))]
    kind = contract.get("ВидДоговора")
    if kind:
        lines.append(f"Вид договора: {_CONTRACT_KINDS.get(kind, kind)}")
    lines.append(f"Контрагент: {_ref_name(counterparties, contract.get('Owner_Key'))}")
    if contract.get("Номер"):
        lines.append(f"Номер: {contract['Номер']}")
    if contract.get("Дата"):
        lines.append(f"Дата заключения: {_format_date(contract['Дата'])}")
    if contract.get("СрокДействия"):
        lines.append(f"Срок действия: до {_format_date(contract['СрокДействия'])}")
    if contract.get("ВалютаВзаиморасчетов"):
        lines.append(f"Валюта взаиморасчётов: {contract['ВалютаВзаиморасчетов']}")
    lines.append(f"Ответственный: {_ref_name(users, contract.get('Ответственный_Key'))}")
    return "\n".join(lines)


def _invoice_text(
    invoice: JsonObject,
    counterparties: Mapping[str, JsonObject],
    contracts: Mapping[str, JsonObject],
    users: Mapping[str, JsonObject],
) -> str:
    title = f"Счёт на оплату покупателю № {invoice.get('Number', '')}"
    if invoice.get("Date"):
        title += f" от {_format_date(invoice['Date'])}"
    lines = [title]
    lines.append("Статус: проведён" if invoice.get("Posted") else "Статус: не проведён")
    lines.append(f"Контрагент: {_ref_name(counterparties, invoice.get('Контрагент_Key'))}")
    lines.append(f"Договор: {_ref_name(contracts, invoice.get('ДоговорКонтрагента_Key'))}")
    lines.append(f"Ответственный: {_ref_name(users, invoice.get('Ответственный_Key'))}")
    if invoice.get("СуммаДокумента") is not None:
        lines.append(f"Сумма документа: {_format_money(invoice['СуммаДокумента'])} руб.")
    if invoice.get("Комментарий"):
        lines.append(f"Комментарий: {invoice['Комментарий']}")
    goods: list[JsonObject] = invoice.get("Товары") or []
    if goods:
        lines.append("Товары и услуги:")
        for line in goods:
            vat = line.get("СтавкаНДС")
            vat_text = f", {_VAT_RATES.get(vat, vat)}" if vat else ""
            lines.append(
                f"{line.get('LineNumber', '-')}. {line.get('Номенклатура', '')}: "
                f"{_format_quantity(line.get('Количество'))} × "
                f"{_format_money(line.get('Цена'))} = "
                f"{_format_money(line.get('Сумма'))} руб.{vat_text}"
            )
    return "\n".join(lines)


def _ref_name(records: Mapping[str, JsonObject], ref_key: str | None) -> str:
    if not ref_key or ref_key == EMPTY_REF:
        return "не указан"
    record = records.get(ref_key)
    if record is None:
        return "не найден в выгрузке"
    return str(record.get("Description", ref_key))


def _format_date(value: str) -> str:
    year, month, day = value[:10].split("-")
    return f"{day}.{month}.{year}"


def _format_money(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value):,.2f}".replace(",", " ").replace(".", ",")


def _format_quantity(value: Any) -> str:
    if value is None:
        return "-"
    number = float(value)
    return str(int(number)) if number.is_integer() else str(number).replace(".", ",")
