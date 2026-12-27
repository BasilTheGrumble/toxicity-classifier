from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from toxicity_classifier.config import AuthSettings
from toxicity_classifier.db.models import PredictionRecord, UserRecord, UserRole
from toxicity_classifier.db.predictions import HistoryCategory
from toxicity_classifier.main import create_app
from toxicity_classifier.services.auth import create_access_token

VIEWER_ID = 1
ADMIN_ID = 2


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Engine]:
    engine = create_engine(f"sqlite:///{tmp_path / 'history.db'}")
    try:
        UserRecord.metadata.tables["users"].create(engine)
        with Session(engine) as session:
            for user_id, role in [(VIEWER_ID, UserRole.VIEWER), (ADMIN_ID, UserRole.ADMIN)]:
                session.add(
                    UserRecord(id=user_id, username=role.value, password_hash="unused", role=role)
                )
            session.commit()
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def client(database: Engine) -> Iterator[TestClient]:
    with (
        patch("toxicity_classifier.main.ToxicityClassifier", autospec=True),
        patch("toxicity_classifier.main.DatabaseSettings"),
        patch("toxicity_classifier.main.create_db_engine", return_value=database),
        TestClient(create_app()) as test_client,
    ):
        yield test_client


def auth_headers(user_id: int) -> dict[str, str]:
    token = create_access_token(user_id, AuthSettings())
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def fetch_history() -> Iterator[MagicMock]:
    with patch("toxicity_classifier.api.routers.predictions.list_predictions") as fetch:
        fetch.return_value = (0, [])
        yield fetch


@pytest.mark.parametrize("header", ["", "Bearer invalid"])
def test_history_requires_token(client: TestClient, fetch_history: MagicMock, header: str) -> None:
    headers = {"Authorization": header} if header else {}
    response = client.get("/history", headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    fetch_history.assert_not_called()


@pytest.mark.parametrize("user_id", [VIEWER_ID, ADMIN_ID])
def test_empty_history(client: TestClient, fetch_history: MagicMock, user_id: int) -> None:
    response = client.get("/history", headers=auth_headers(user_id))

    assert response.status_code == 200
    assert response.json() == {"total": 0, "limit": 20, "offset": 0, "items": []}
    fetch_history.assert_called_once_with(ANY, category=None, limit=20, offset=0)


@pytest.mark.parametrize(
    ("labels", "is_toxic", "probabilities"),
    [
        ([], False, {"insult": 0.01, "threat": 0.02, "obscenity": 0.03}),
        (["insult", "threat"], True, {"insult": 0.8, "threat": 0.9, "obscenity": 0.01}),
    ],
)
def test_history_item(
    client: TestClient,
    fetch_history: MagicMock,
    labels: list[str],
    is_toxic: bool,
    probabilities: dict[str, float],
) -> None:
    record = PredictionRecord(
        id=7,
        created_at=datetime(2026, 12, 25, 12, 30, tzinfo=UTC),
        text="  Исходный комментарий  ",
        model_version="model-v0.9.0",
        labels=labels,
        probabilities=probabilities,
    )
    fetch_history.return_value = (12, [record])

    response = client.get("/history?limit=1&offset=5", headers=auth_headers(VIEWER_ID))

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "total": 12,
        "limit": 1,
        "offset": 5,
        "items": [
            {
                "id": 7,
                "created_at": "2026-12-25T12:30:00Z",
                "text": record.text,
                "model_version": record.model_version,
                "is_toxic": is_toxic,
                "labels": labels,
                "probabilities": probabilities,
            }
        ],
    }


@pytest.mark.parametrize("category", list(HistoryCategory))
def test_history_filters_and_offset(
    client: TestClient, fetch_history: MagicMock, category: HistoryCategory
) -> None:
    fetch_history.return_value = (4, [])
    response = client.get(
        f"/history?category={category.value}&limit=10&offset=5",
        headers=auth_headers(VIEWER_ID),
    )

    assert response.status_code == 200
    assert response.json() == {"total": 4, "limit": 10, "offset": 5, "items": []}
    fetch_history.assert_called_once_with(ANY, category=category, limit=10, offset=5)


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "offset=-1", "category=unknown"])
def test_invalid_history_query(client: TestClient, fetch_history: MagicMock, query: str) -> None:
    response = client.get(f"/history?{query}", headers=auth_headers(VIEWER_ID))

    assert response.status_code == 422
    fetch_history.assert_not_called()


def test_history_database_unavailable(client: TestClient, fetch_history: MagicMock) -> None:
    fetch_history.side_effect = OperationalError(None, None, Exception("offline"))
    response = client.get("/history", headers=auth_headers(VIEWER_ID))

    assert response.status_code == 503
    assert response.json() == {"detail": "База данных недоступна"}


@pytest.fixture
def history_db(database: Engine) -> Engine:
    # Для DELETE достаточно таблицы с id без специфичных для PostgreSQL ARRAY и JSONB.
    with database.begin() as connection:
        connection.exec_driver_sql("CREATE TABLE predictions (id INTEGER PRIMARY KEY)")
        connection.exec_driver_sql("INSERT INTO predictions (id) VALUES (1), (2)")
    return database


def prediction_ids(engine: Engine) -> list[int]:
    with Session(engine) as session:
        return list(session.scalars(select(PredictionRecord.id).order_by(PredictionRecord.id)))


@pytest.mark.parametrize("header", ["", "Bearer invalid"])
def test_delete_requires_token(client: TestClient, history_db: Engine, header: str) -> None:
    headers = {"Authorization": header} if header else {}
    response = client.delete("/history", headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert prediction_ids(history_db) == [1, 2]


def test_viewer_cannot_delete_history(client: TestClient, history_db: Engine) -> None:
    response = client.delete("/history", headers=auth_headers(VIEWER_ID))

    assert response.status_code == 403
    assert response.json() == {"detail": "Недостаточно прав"}
    assert prediction_ids(history_db) == [1, 2]


def test_demoted_admin_cannot_delete_history(client: TestClient, history_db: Engine) -> None:
    headers = auth_headers(ADMIN_ID)
    with Session(history_db) as session:
        user = session.get(UserRecord, ADMIN_ID)
        assert user is not None
        user.role = UserRole.VIEWER
        session.commit()

    response = client.delete("/history", headers=headers)

    assert response.status_code == 403
    assert prediction_ids(history_db) == [1, 2]


@pytest.mark.parametrize("url, body", [("/history?category=threat", b""), ("/history", b"{}")])
def test_delete_rejects_filters_and_body(
    client: TestClient, history_db: Engine, url: str, body: bytes
) -> None:
    response = client.request("DELETE", url, headers=auth_headers(ADMIN_ID), content=body)

    assert response.status_code == 400
    assert prediction_ids(history_db) == [1, 2]


def test_admin_can_clear_history_twice(client: TestClient, history_db: Engine) -> None:
    headers = auth_headers(ADMIN_ID)
    for _ in range(2):
        response = client.delete("/history", headers=headers)

        assert response.status_code == 204
        assert response.content == b""
        assert prediction_ids(history_db) == []

    for user_id in (VIEWER_ID, ADMIN_ID):
        assert client.get("/me", headers=auth_headers(user_id)).status_code == 200


def test_delete_commit_failure(client: TestClient, history_db: Engine) -> None:
    error = OperationalError(None, None, Exception("offline"))
    with patch.object(Session, "commit", side_effect=error):
        response = client.delete("/history", headers=auth_headers(ADMIN_ID))

    assert response.status_code == 503
    assert response.json() == {"detail": "База данных недоступна"}
    assert prediction_ids(history_db) == [1, 2]


def test_history_openapi() -> None:
    paths = create_app().openapi()["paths"]
    assert paths["/history"]["get"]["security"] == [{"HTTPBearer": []}]
    assert "security" not in paths["/forward"]["post"]

    delete = paths["/history"]["delete"]
    assert delete["security"] == [{"HTTPBearer": []}]
    assert "requestBody" not in delete
    assert "content" not in delete["responses"]["204"]
    assert {"204", "400", "401", "403", "503"} <= delete["responses"].keys()
