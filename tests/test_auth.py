from collections.abc import Iterator
from pathlib import Path
from secrets import token_hex
from time import time
from unittest.mock import patch

import jwt
import pytest
from fastapi import Depends
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from toxicity_classifier.api.dependencies import require_admin
from toxicity_classifier.config import AuthSettings
from toxicity_classifier.db.models import UserRecord, UserRole
from toxicity_classifier.main import create_app
from toxicity_classifier.services.auth import hash_password

PASSWORD = "  Пароль для тестов  "
LOGIN = {"username": "alice", "password": PASSWORD}


@pytest.fixture(scope="module")
def password_hash() -> str:
    return hash_password(PASSWORD)


@pytest.fixture
def database(tmp_path: Path, password_hash: str) -> Iterator[Engine]:
    engine = create_engine(f"sqlite:///{tmp_path / 'users.db'}")
    UserRecord.metadata.tables["users"].create(engine)
    with Session(engine) as session:
        session.add(
            UserRecord(id=1, username="alice", password_hash=password_hash, role=UserRole.VIEWER)
        )
        session.commit()
    yield engine
    engine.dispose()


@pytest.fixture
def client(database: Engine) -> Iterator[TestClient]:
    app = create_app()

    @app.get("/admin-test", dependencies=[Depends(require_admin)])
    def admin_only() -> bool:
        return True

    with (
        patch("toxicity_classifier.main.ToxicityClassifier", autospec=True),
        patch("toxicity_classifier.main.DatabaseSettings"),
        patch("toxicity_classifier.main.create_db_engine", return_value=database),
        TestClient(app) as test_client,
    ):
        yield test_client


def login(client: TestClient) -> dict[str, str]:
    response = client.post("/token", json=LOGIN)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert data["token_type"] == "bearer"
    return {"Authorization": f"Bearer {data['access_token']}"}


def test_token_and_me(client: TestClient) -> None:
    headers = login(client)
    token = headers["Authorization"].removeprefix("Bearer ")
    claims = jwt.decode(token, AuthSettings().jwt_secret.get_secret_value(), algorithms=["HS256"])
    assert set(claims) == {"sub", "iat", "exp"}
    assert claims["sub"] == "1"
    assert claims["exp"] - claims["iat"] == 1800

    response = client.get("/me", headers=headers)
    assert response.status_code == 200
    assert response.json() == {"username": "alice", "role": "viewer"}


@pytest.mark.parametrize("changes", [{"username": "bob"}, {"password": PASSWORD.strip()}])
def test_bad_credentials(client: TestClient, changes: dict[str, str]) -> None:
    response = client.post("/token", json=LOGIN | changes)
    assert response.status_code == 401
    assert response.json() == {"detail": "Неверный логин или пароль"}


@pytest.mark.parametrize(
    "payload",
    [{"password": PASSWORD}, LOGIN | {"username": "x\x00y"}, LOGIN | {"role": "admin"}],
)
def test_invalid_login_body(client: TestClient, payload: dict[str, str]) -> None:
    response = client.post("/token", json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": "Некорректный запрос токена"}


@pytest.mark.parametrize("header", ["", "Basic abc", "Bearer invalid"])
def test_missing_or_invalid_token(client: TestClient, header: str) -> None:
    response = client.get("/me", headers={"Authorization": header} if header else {})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("case", ["expired", "wrong_key", "no_exp", "no_iat", "no_sub", "bad_id"])
def test_rejected_claims(client: TestClient, case: str) -> None:
    now = int(time())
    claims = {"sub": "1", "iat": now - 60, "exp": now + 60}
    key = AuthSettings().jwt_secret.get_secret_value()
    if case == "expired":
        claims["exp"] = now - 1
    elif case == "wrong_key":
        key = token_hex(32)
    elif case == "bad_id":
        claims["sub"] = "abc"
    else:
        del claims[case.removeprefix("no_")]

    token = jwt.encode(claims, key, algorithm="HS256")
    response = client.get("/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_permissions_follow_database(client: TestClient, database: Engine) -> None:
    headers = login(client)
    assert client.get("/admin-test", headers=headers).status_code == 403

    with Session(database) as session:
        user = session.get(UserRecord, 1)
        assert user is not None
        user.role = UserRole.ADMIN
        session.commit()

    assert client.get("/admin-test", headers=headers).status_code == 200
    assert client.get("/me", headers=headers).json()["role"] == "admin"

    with Session(database) as session:
        user = session.get(UserRecord, 1)
        assert user is not None
        user.is_active = False
        session.commit()

    assert client.get("/me", headers=headers).status_code == 401
    assert client.post("/token", json=LOGIN).status_code == 401


def test_database_unavailable(client: TestClient) -> None:
    with patch("toxicity_classifier.services.auth.get_user_by_username") as lookup:
        lookup.side_effect = OperationalError(None, None, Exception("offline"))
        assert client.post("/token", json=LOGIN).status_code == 503


def test_short_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOXICITY_AUTH_JWT_SECRET", "short")
    with pytest.raises(ValidationError):
        AuthSettings()


def test_malformed_json(client: TestClient) -> None:
    response = client.post(
        "/token",
        content=b'{"password": "do-not-echo",',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert "do-not-echo" not in response.text


def test_deleted_user(client: TestClient, database: Engine) -> None:
    headers = login(client)
    with Session(database) as session:
        user = session.get(UserRecord, 1)
        assert user is not None
        session.delete(user)
        session.commit()
    assert client.get("/me", headers=headers).status_code == 401


def test_openapi() -> None:
    schema = create_app().openapi()
    scheme = schema["components"]["securitySchemes"]["HTTPBearer"]
    assert scheme["scheme"] == "bearer"
    assert schema["paths"]["/me"]["get"]["security"] == [{"HTTPBearer": []}]
    assert "security" not in schema["paths"]["/token"]["post"]
    assert "/admin-test" not in schema["paths"]
