import json
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import quote

import httpx

from corp_rag.config import Settings, get_settings

logger = logging.getLogger(__name__)

JsonObject = dict[str, Any]


class OneCError(RuntimeError):
    pass


class OneCAuthError(OneCError):
    pass


class OneCEntityNotFoundError(OneCError):
    pass


class OneCClient:
    def __init__(
        self,
        base_url: str,
        username: str = "",
        password: str = "",
        page_size: int = 100,
        timeout: float = 30.0,
        http: httpx.Client | None = None,
    ) -> None:
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self._base_url = base_url.rstrip("/")
        self._page_size = page_size
        self._owns_http = http is None
        self._http = http or httpx.Client(
            auth=httpx.BasicAuth(username, password),
            timeout=httpx.Timeout(timeout),
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            base_url=settings.onec_base_url,
            username=settings.onec_username,
            password=settings.onec_password.get_secret_value(),
            page_size=settings.onec_page_size,
            timeout=settings.onec_timeout,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def entity_url(self, entity: str) -> str:
        return f"{self._base_url}/{quote(entity, safe='')}"

    def iter_entity(self, entity: str) -> Iterator[JsonObject]:
        skip = 0
        while True:
            page = self._fetch_page(entity, top=self._page_size, skip=skip)
            yield from page
            if len(page) < self._page_size:
                return
            skip += self._page_size

    def _fetch_page(self, entity: str, top: int, skip: int) -> list[JsonObject]:
        url = self.entity_url(entity)
        params = {"$format": "json", "$top": str(top), "$skip": str(skip)}
        try:
            response = self._http.get(url, params=params)
        except httpx.TimeoutException as exc:
            raise OneCError(f"1С: таймаут запроса к {url} ({entity})") from exc
        except httpx.TransportError as exc:
            raise OneCError(f"1С: не удалось подключиться к {url}: {exc}") from exc

        if response.status_code == httpx.codes.UNAUTHORIZED:
            raise OneCAuthError(
                f"1С: 401 Unauthorized для {entity}. Проверьте ONEC_USERNAME и ONEC_PASSWORD."
            )
        if response.status_code == httpx.codes.NOT_FOUND:
            raise OneCEntityNotFoundError(
                f"1С: 404 Not Found для {entity} ({url}). "
                "Проверьте имя сущности и ONEC_BASE_URL; сущность должна быть "
                "опубликована в составе стандартного интерфейса OData."
            )
        if response.is_error:
            raise OneCError(f"1С: HTTP {response.status_code} для {entity}: {response.text[:300]}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise OneCError(
                f"1С: ответ для {entity} не является JSON: {response.text[:300]}"
            ) from exc
        value = payload.get("value") if isinstance(payload, dict) else None
        if not isinstance(value, list):
            raise OneCError(f"1С: в ответе для {entity} нет массива 'value'")
        return value


def dump_entity(client: OneCClient, entity: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{entity}.jsonl"
    tmp = target.with_name(target.name + ".tmp")
    count = 0
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for record in client.iter_entity(entity):
                fh.write(json.dumps(record, ensure_ascii=False))
                fh.write("\n")
                count += 1
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return count


def fetch_all(settings: Settings) -> dict[str, int]:
    out_dir = settings.raw_dir / "1c"
    counts: dict[str, int] = {}
    with OneCClient.from_settings(settings) as client:
        for entity in settings.onec_entities:
            counts[entity] = dump_entity(client, entity, out_dir)
            logger.info("%s: %d записей -> %s", entity, counts[entity], out_dir)
    return counts


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        fetch_all(get_settings())
    except OneCError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
