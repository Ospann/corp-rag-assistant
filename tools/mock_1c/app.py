import secrets
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from tools.mock_1c.data import build_dataset

ODATA_PREFIX = "/odata/standard.odata"


class MockSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MOCK_1C_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    username: str = ""
    password: SecretStr = SecretStr("")


class ODataError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


app = FastAPI(title="Mock 1С OData")
_basic = HTTPBasic(auto_error=False)


@app.exception_handler(ODataError)
async def _odata_error_handler(_: Request, exc: ODataError) -> JSONResponse:
    headers = {"WWW-Authenticate": 'Basic realm="1C"'} if exc.status_code == 401 else None
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "odata.error": {
                "code": str(exc.status_code),
                "message": {"lang": "ru", "value": exc.message},
            }
        },
        headers=headers,
    )


def require_auth(
    credentials: Annotated[HTTPBasicCredentials | None, Depends(_basic)],
) -> None:
    settings = MockSettings()
    expected_user = settings.username.encode()
    expected_password = settings.password.get_secret_value().encode()
    if credentials is None or not expected_user or not expected_password:
        raise ODataError(401, "Требуется аутентификация")
    user_ok = secrets.compare_digest(credentials.username.encode(), expected_user)
    password_ok = secrets.compare_digest(credentials.password.encode(), expected_password)
    if not (user_ok and password_ok):
        raise ODataError(401, "Неверное имя пользователя или пароль")


@app.get(f"{ODATA_PREFIX}/{{entity}}", dependencies=[Depends(require_auth)])
def get_entity(
    entity: str,
    request: Request,
    fmt: Annotated[str | None, Query(alias="$format")] = None,
    orderby: Annotated[str | None, Query(alias="$orderby")] = None,
    top: Annotated[int | None, Query(alias="$top", ge=0)] = None,
    skip: Annotated[int, Query(alias="$skip", ge=0)] = 0,
) -> dict[str, Any]:
    if fmt != "json":
        raise ODataError(400, "Поддерживается только $format=json")
    dataset = build_dataset()
    if entity not in dataset:
        raise ODataError(404, f"Не найден ресурс: {entity}")
    records = dataset[entity]
    if orderby:
        field = orderby.strip()
        if any(field not in record for record in records):
            raise ODataError(400, f"Неизвестное поле в $orderby: {field}")
        records = sorted(records, key=lambda record: record[field])
    page = records[skip:] if top is None else records[skip : skip + top]
    base = str(request.base_url).rstrip("/") + ODATA_PREFIX
    return {"odata.metadata": f"{base}/$metadata#{entity}", "value": page}
