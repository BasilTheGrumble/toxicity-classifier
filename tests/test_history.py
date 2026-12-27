from collections.abc import Iterator
from contextlib import nullcontext
from datetime import UTC, datetime
from unittest.mock import MagicMock, create_autospec, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from toxicity_classifier.config import AuthSettings
from toxicity_classifier.db.models import PredictionRecord, UserRecord, UserRole
from toxicity_classifier.db.predictions import HistoryCategory
from toxicity_classifier.main import create_app
from toxicity_classifier.services.auth import create_access_token


@pytest.fixture
def db_session() -> MagicMock:
    session = create_autospec(Session, instance=True)
    session.get.return_value = UserRecord(
        id=1, username="alice", role=UserRole.VIEWER, is_active=True
    )
    return session


@pytest.fixture
def client(db_session: MagicMock) -> Iterator[TestClient]:
    with (
        patch("toxicity_classifier.main.ToxicityClassifier", autospec=True),
        patch("toxicity_classifier.main.DatabaseSettings"),
        patch("toxicity_classifier.main.create_db_engine"),
        patch(
            "toxicity_classifier.main.create_session_factory",
            return_value=lambda: nullcontext(db_session),
        ),
        TestClient(create_app()) as test_client,
    ):
        yield test_client


@pytest.fixture
def headers() -> dict[str, str]:
    token = create_access_token(1, AuthSettings())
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


@pytest.mark.parametrize("role", list(UserRole))
def test_empty_history(
    client: TestClient,
    headers: dict[str, str],
    db_session: MagicMock,
    fetch_history: MagicMock,
    role: UserRole,
) -> None:
    db_session.get.return_value.role = role
    response = client.get("/history", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"total": 0, "limit": 20, "offset": 0, "items": []}
    db_session.get.assert_called_once_with(UserRecord, 1)
    fetch_history.assert_called_once_with(db_session, category=None, limit=20, offset=0)


@pytest.mark.parametrize(
    ("labels", "is_toxic", "probabilities"),
    [
        ([], False, {"insult": 0.01, "threat": 0.02, "obscenity": 0.03}),
        (["insult", "threat"], True, {"insult": 0.8, "threat": 0.9, "obscenity": 0.01}),
    ],
)
def test_history_item(
    client: TestClient,
    headers: dict[str, str],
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

    response = client.get("/history?limit=1&offset=5", headers=headers)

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
    client: TestClient,
    headers: dict[str, str],
    db_session: MagicMock,
    fetch_history: MagicMock,
    category: HistoryCategory,
) -> None:
    fetch_history.return_value = (4, [])
    response = client.get(f"/history?category={category.value}&limit=10&offset=5", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"total": 4, "limit": 10, "offset": 5, "items": []}
    fetch_history.assert_called_once_with(db_session, category=category, limit=10, offset=5)


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "offset=-1", "category=unknown"])
def test_invalid_history_query(
    client: TestClient, headers: dict[str, str], fetch_history: MagicMock, query: str
) -> None:
    response = client.get(f"/history?{query}", headers=headers)

    assert response.status_code == 422
    fetch_history.assert_not_called()


def test_history_database_unavailable(
    client: TestClient, headers: dict[str, str], fetch_history: MagicMock
) -> None:
    fetch_history.side_effect = OperationalError(None, None, Exception("offline"))
    response = client.get("/history", headers=headers)

    assert response.status_code == 503
    assert response.json() == {"detail": "База данных недоступна"}


def test_history_openapi() -> None:
    paths = create_app().openapi()["paths"]
    assert paths["/history"]["get"]["security"] == [{"HTTPBearer": []}]
    assert "security" not in paths["/forward"]["post"]
