import json
import logging
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import quote

import httpx

from corp_rag.config import Settings, get_settings

logger = logging.getLogger(__name__)

JsonObject = dict[str, Any]

RETRY_STATUSES = frozenset({429, 502, 503, 504})
MAX_RETRY_AFTER = 30.0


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
        max_retries: int = 3,
        backoff: float = 0.5,
        include_deleted: bool = False,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if backoff < 0:
            raise ValueError("backoff must be non-negative")
        self._base_url = base_url.rstrip("/")
        self._page_size = page_size
        self._max_retries = max_retries
        self._backoff = backoff
        self._include_deleted = include_deleted
        self._sleep = sleep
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
            max_retries=settings.onec_max_retries,
            backoff=settings.onec_backoff,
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
            for record in page:
                if self._include_deleted or record.get("DeletionMark") is not True:
                    yield record
            if len(page) < self._page_size:
                return
            skip += self._page_size

    def _fetch_page(self, entity: str, top: int, skip: int) -> list[JsonObject]:
        url = self.entity_url(entity)
        params = {
            "$format": "json",
            "$orderby": "Ref_Key",
            "$top": str(top),
            "$skip": str(skip),
        }
        response = self._get_with_retries(url, entity, params)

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
            detail = _odata_error_message(response)
            suffix = f": {detail}" if detail else ""
            raise OneCError(f"1С: HTTP {response.status_code} для {entity}{suffix}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise OneCError(f"1С: ответ для {entity} не является JSON") from exc
        value = payload.get("value") if isinstance(payload, dict) else None
        if not isinstance(value, list):
            raise OneCError(f"1С: в ответе для {entity} нет массива 'value'")
        return value

    def _get_with_retries(self, url: str, entity: str, params: dict[str, str]) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = self._http.get(url, params=params)
            except httpx.TimeoutException as exc:
                if attempt >= self._max_retries:
                    raise OneCError(f"1С: таймаут запроса к {url} ({entity})") from exc
                reason = "таймаут"
                delay = self._backoff_delay(attempt)
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise OneCError(f"1С: не удалось подключиться к {url}: {exc}") from exc
                reason = type(exc).__name__
                delay = self._backoff_delay(attempt)
            else:
                if response.status_code not in RETRY_STATUSES or attempt >= self._max_retries:
                    return response
                reason = f"HTTP {response.status_code}"
                retry_after = _retry_after(response)
                delay = self._backoff_delay(attempt) if retry_after is None else retry_after
            attempt += 1
            logger.warning(
                "1С: %s для %s, повтор %d/%d через %.1f с",
                reason,
                entity,
                attempt,
                self._max_retries,
                delay,
            )
            self._sleep(delay)

    def _backoff_delay(self, attempt: int) -> float:
        return float(self._backoff * 2**attempt)


def _retry_after(response: httpx.Response) -> float | None:
    header = response.headers.get("Retry-After")
    if header is None:
        return None
    try:
        seconds = float(header)
    except ValueError:
        return None
    if seconds < 0:
        return None
    return min(seconds, MAX_RETRY_AFTER)


def _odata_error_message(response: httpx.Response) -> str | None:
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("odata.error")
    if not isinstance(error, dict):
        return None
    message = error.get("message")
    if not isinstance(message, dict):
        return None
    value = message.get("value")
    return value if isinstance(value, str) else None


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
