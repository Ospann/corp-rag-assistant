import random
import uuid
from datetime import date, timedelta
from decimal import Decimal
from functools import lru_cache
from typing import Any

Record = dict[str, Any]

USERS = "Catalog_Пользователи"
COUNTERPARTIES = "Catalog_Контрагенты"
CONTRACTS = "Catalog_ДоговорыКонтрагентов"
INVOICES = "Document_СчетНаОплатуПокупателю"

EMPTY_REF = "00000000-0000-0000-0000-000000000000"
_NAMESPACE = uuid.UUID("6f1c2a5e-1c00-4d1c-9a1c-000000000001")

_USERS: list[tuple[str, str]] = [
    ("Смирнова Елена Викторовна", "Руководитель"),
    ("Кузнецов Дмитрий Андреевич", "Менеджер"),
    ("Павлова Ольга Сергеевна", "Бухгалтер"),
    ("Орлов Игорь Николаевич", "Юрист"),
]

_COMPANY_NAMES: list[str] = [
    "Альфа-Снаб",
    "СеверСталь Трейд",
    "ТехноЛайн",
    "Вектор",
    "СтройИнвест",
    "Ромашка",
    "Байкал-Логистик",
    "Меридиан",
    "ПромКомплект",
    "Энергосервис",
    "Горизонт",
    "АгроПродукт",
    "Уральские Машины",
    "Сибирский Лес",
    "Невский Терминал",
    "МедТехника",
    "Волга-Транс",
    "ИнфоСистемы",
    "Кристалл",
    "Фарватер",
]
_ENTREPRENEURS: list[str] = [
    "Иванов Сергей Петрович",
    "Захарова Марина Олеговна",
    "Беляев Артём Ильич",
    "Тимофеева Анна Павловна",
    "Григорьев Олег Викторович",
]
_FORMS: list[tuple[str, str]] = [
    ("ООО", "Общество с ограниченной ответственностью"),
    ("АО", "Акционерное общество"),
    ("ПАО", "Публичное акционерное общество"),
]
_CITIES: list[tuple[str, str]] = [
    ("77", "г. Москва"),
    ("78", "г. Санкт-Петербург"),
    ("66", "г. Екатеринбург"),
    ("54", "г. Новосибирск"),
    ("16", "г. Казань"),
    ("52", "г. Нижний Новгород"),
    ("63", "г. Самара"),
    ("38", "г. Иркутск"),
]
_STREETS: list[str] = [
    "ул. Ленина",
    "пр-т Мира",
    "ул. Гагарина",
    "ул. Садовая",
    "ул. Промышленная",
    "Невский пр-т",
    "ул. Советская",
    "ул. Заводская",
]
_PRODUCTS: list[tuple[str, int, int]] = [
    ("Ноутбук Lenovo ThinkPad E14", 68000, 92000),
    ('Монитор Dell 27"', 21000, 34000),
    ("Бумага офисная А4, 500 л.", 380, 520),
    ("Картридж HP 59A", 7200, 9800),
    ("Кресло офисное", 9500, 18000),
    ("Сервер Dell PowerEdge R650", 640000, 910000),
    ("Коммутатор Cisco Catalyst 9200", 120000, 185000),
    ("Услуги по монтажу оборудования", 15000, 60000),
    ("Техническое обслуживание (месяц)", 25000, 80000),
    ("Лицензия 1С:Бухгалтерия 8 ПРОФ", 26000, 34000),
    ("Цемент М500, мешок 50 кг", 480, 620),
    ("Арматура А500С 12 мм, т", 54000, 68000),
]
_COMMENTS: list[str] = [
    "",
    "",
    "Оплата в течение 5 банковских дней",
    "Счёт по заявке клиента",
    "Предоплата 50%",
    "Срочная поставка",
    "Согласовано с руководителем",
    "Доставка за счёт поставщика",
]


def _ref(kind: str, index: int) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{kind}:{index}"))


def _inn(rng: random.Random, region: str) -> str:
    digits = [int(c) for c in region] + [rng.randint(0, 9) for _ in range(7)]
    weights = [2, 4, 10, 3, 5, 9, 4, 6, 8]
    check = sum(d * w for d, w in zip(digits, weights, strict=True)) % 11 % 10
    return "".join(map(str, digits)) + str(check)


def _inn_individual(rng: random.Random, region: str) -> str:
    digits = [int(c) for c in region] + [rng.randint(0, 9) for _ in range(8)]
    w11 = [7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    digits.append(sum(d * w for d, w in zip(digits, w11, strict=True)) % 11 % 10)
    w12 = [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    digits.append(sum(d * w for d, w in zip(digits, w12, strict=True)) % 11 % 10)
    return "".join(map(str, digits))


def _dt(d: date) -> str:
    return f"{d.isoformat()}T00:00:00"


def _money(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01")))


def _users() -> list[Record]:
    return [
        {
            "Ref_Key": _ref("user", i),
            "DataVersion": f"AAAAAQAAAA{i}=",
            "DeletionMark": False,
            "Code": f"{i + 1:09d}",
            "Description": name,
            "Роль": role,
        }
        for i, (name, role) in enumerate(_USERS)
    ]


def _counterparties(rng: random.Random) -> list[Record]:
    records: list[Record] = []
    for i, name in enumerate(_COMPANY_NAMES):
        short_form, full_form = rng.choice(_FORMS)
        region, city = rng.choice(_CITIES)
        records.append(
            {
                "Ref_Key": _ref("counterparty", i),
                "DataVersion": f"AAAAAgAAAA{i}=",
                "DeletionMark": False,
                "Code": f"{i + 1:09d}",
                "Description": f"{short_form} «{name}»",
                "НаименованиеПолное": f"{full_form} «{name}»",
                "ИНН": _inn(rng, region),
                "КПП": f"{region}{rng.randint(1, 99):02d}01001",
                "ЮридическоеФизическоеЛицо": "ЮридическоеЛицо",
                "ЮридическийАдрес": (
                    f"{rng.randint(100000, 699999)}, {city}, "
                    f"{rng.choice(_STREETS)}, д. {rng.randint(1, 120)}"
                ),
            }
        )
    for j, person in enumerate(_ENTREPRENEURS):
        i = len(_COMPANY_NAMES) + j
        region, city = rng.choice(_CITIES)
        records.append(
            {
                "Ref_Key": _ref("counterparty", i),
                "DataVersion": f"AAAAAgAAAA{i}=",
                "DeletionMark": False,
                "Code": f"{i + 1:09d}",
                "Description": f"ИП {person}",
                "НаименованиеПолное": f"Индивидуальный предприниматель {person}",
                "ИНН": _inn_individual(rng, region),
                "КПП": "",
                "ЮридическоеФизическоеЛицо": "ФизическоеЛицо",
                "ЮридическийАдрес": (
                    f"{rng.randint(100000, 699999)}, {city}, "
                    f"{rng.choice(_STREETS)}, д. {rng.randint(1, 120)}, кв. {rng.randint(1, 200)}"
                ),
            }
        )
    return records


def _contracts(
    rng: random.Random, counterparties: list[Record], users: list[Record]
) -> list[Record]:
    responsible_pool = [u for u in users if u["Роль"] in ("Менеджер", "Юрист", "Руководитель")]
    records: list[Record] = []
    for i in range(30):
        owner = counterparties[i % len(counterparties)]
        kind = "СПокупателем" if i < 22 else "СПоставщиком"
        signed = date(2024, 1, 9) + timedelta(days=rng.randint(0, 600))
        number = f"{signed.year % 100:02d}-{i + 1:03d}"
        kind_text = "поставки" if kind == "СПокупателем" else "закупки"
        records.append(
            {
                "Ref_Key": _ref("contract", i),
                "DataVersion": f"AAAAAwAAAA{i}=",
                "DeletionMark": False,
                "Code": f"{i + 1:09d}",
                "Description": f"Договор {kind_text} № {number} от {signed:%d.%m.%Y}",
                "Owner_Key": owner["Ref_Key"],
                "Номер": number,
                "Дата": _dt(signed),
                "ВидДоговора": kind,
                "ВалютаВзаиморасчетов": "RUB",
                "СрокДействия": _dt(date(signed.year + 1, 12, 31)),
                "Ответственный_Key": rng.choice(responsible_pool)["Ref_Key"],
            }
        )
    return records


def _invoices(rng: random.Random, contracts: list[Record], users: list[Record]) -> list[Record]:
    buyer_contracts = [c for c in contracts if c["ВидДоговора"] == "СПокупателем"]
    responsible_pool = [u for u in users if u["Роль"] in ("Менеджер", "Бухгалтер")]
    records: list[Record] = []
    for i in range(30):
        contract = buyer_contracts[i % len(buyer_contracts)]
        contract_date = date.fromisoformat(contract["Дата"][:10])
        doc_date = contract_date + timedelta(days=rng.randint(1, 200))
        doc_time = f"{rng.randint(9, 18):02d}:{rng.randint(0, 59):02d}:00"
        lines: list[Record] = []
        total = Decimal(0)
        for line_no, (product, low, high) in enumerate(
            rng.sample(_PRODUCTS, rng.randint(1, 4)), start=1
        ):
            qty = Decimal(rng.randint(1, 20))
            price = Decimal(rng.randint(low, high))
            amount = qty * price
            total += amount
            lines.append(
                {
                    "LineNumber": str(line_no),
                    "Номенклатура": product,
                    "Количество": float(qty),
                    "Цена": _money(price),
                    "Сумма": _money(amount),
                    "СтавкаНДС": "НДС20",
                }
            )
        records.append(
            {
                "Ref_Key": _ref("invoice", i),
                "DataVersion": f"AAAABAAAAA{i}=",
                "DeletionMark": False,
                "Number": f"0000-{i + 1:06d}",
                "Date": f"{doc_date.isoformat()}T{doc_time}",
                "Posted": rng.random() > 0.1,
                "Контрагент_Key": contract["Owner_Key"],
                "ДоговорКонтрагента_Key": contract["Ref_Key"],
                "СуммаДокумента": _money(total),
                "Комментарий": rng.choice(_COMMENTS),
                "Ответственный_Key": (
                    contract["Ответственный_Key"]
                    if rng.random() < 0.5
                    else rng.choice(responsible_pool)["Ref_Key"]
                ),
                "Товары": lines,
            }
        )
    return records


@lru_cache
def build_dataset() -> dict[str, list[Record]]:
    rng = random.Random(42)
    users = _users()
    counterparties = _counterparties(rng)
    contracts = _contracts(rng, counterparties, users)
    invoices = _invoices(rng, contracts, users)
    return {
        USERS: users,
        COUNTERPARTIES: counterparties,
        CONTRACTS: contracts,
        INVOICES: invoices,
    }
