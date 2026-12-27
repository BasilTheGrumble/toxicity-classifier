from collections.abc import Iterator
from contextlib import nullcontext
from unittest.mock import MagicMock, create_autospec, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from toxicity_classifier.api.timing import ResponseTimes
from toxicity_classifier.config import AuthSettings
from toxicity_classifier.db.models import UserRecord, UserRole
from toxicity_classifier.db.predictions import PredictionCounts
from toxicity_classifier.main import create_app
from toxicity_classifier.services.auth import create_access_token
from toxicity_classifier.services.inference import Prediction


@pytest.fixture
def db_session() -> MagicMock:
    session = create_autospec(Session, instance=True)
    session.get.return_value = UserRecord(
        id=1, username="viewer", role=UserRole.VIEWER, is_active=True
    )
    return session


@pytest.fixture
def headers() -> dict[str, str]:
    token = create_access_token(1, AuthSettings())
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def counts() -> Iterator[MagicMock]:
    with patch("toxicity_classifier.api.routers.predictions.get_prediction_counts") as fetch:
        fetch.return_value = PredictionCounts(
            total=0, toxic=0, neutral=0, insult=0, threat=0, obscenity=0
        )
        yield fetch


@pytest.fixture
def app(db_session: MagicMock, counts: MagicMock) -> Iterator[FastAPI]:
    with (
        patch("toxicity_classifier.main.ToxicityClassifier", autospec=True) as classifier,
        patch("toxicity_classifier.main.DatabaseSettings"),
        patch("toxicity_classifier.main.create_db_engine"),
        patch(
            "toxicity_classifier.main.create_session_factory",
            return_value=lambda: nullcontext(db_session),
        ),
    ):
        classifier.return_value.predict.return_value = Prediction(
            labels=(), probabilities={"insult": 0.1, "threat": 0.1, "obscenity": 0.1}
        )
        yield create_app()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("header", ["", "Bearer invalid"])
def test_stats_requires_token(client: TestClient, counts: MagicMock, header: str) -> None:
    response = client.get("/stats", headers={"Authorization": header} if header else {})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    counts.assert_not_called()


def test_stats_inactive_user(
    client: TestClient, headers: dict[str, str], db_session: MagicMock, counts: MagicMock
) -> None:
    db_session.get.return_value.is_active = False
    assert client.get("/stats", headers=headers).status_code == 401
    counts.assert_not_called()


@pytest.mark.parametrize("role", [UserRole.VIEWER, UserRole.ADMIN])
def test_stats_with_history_and_no_timings(
    client: TestClient,
    headers: dict[str, str],
    db_session: MagicMock,
    counts: MagicMock,
    role: UserRole,
) -> None:
    db_session.get.return_value.role = role
    counts.return_value = PredictionCounts(
        total=5, toxic=3, neutral=2, insult=2, threat=2, obscenity=1
    )

    response = client.get("/stats", headers=headers)

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "predictions": {
            "total": 5,
            "toxic": 3,
            "neutral": 2,
            "labels": {"insult": 2, "threat": 2, "obscenity": 1},
        },
        "response_time_ms": {
            "window_size": 1000,
            "count": 0,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
        },
    }
    counts.assert_called_once_with(db_session)


def test_stats_database_unavailable(
    client: TestClient, headers: dict[str, str], counts: MagicMock
) -> None:
    counts.side_effect = OperationalError(None, None, Exception("offline"))

    response = client.get("/stats", headers=headers)

    assert response.status_code == 503
    assert response.json() == {"detail": "База данных недоступна"}


def test_only_successful_forward_is_timed(
    client: TestClient, headers: dict[str, str], db_session: MagicMock
) -> None:
    with patch("toxicity_classifier.main.perf_counter", side_effect=[1.0, 1.125]):
        assert client.post("/forward", json={"text": "Спасибо!"}).status_code == 200

    assert client.get("/info").status_code == 200
    assert client.get("/me", headers=headers).status_code == 200
    assert client.post("/forward", json={"text": " "}).status_code == 422
    db_session.commit.side_effect = OperationalError(None, None, Exception("offline"))
    assert client.post("/forward", json={"text": "Привет!"}).status_code == 503

    for _ in range(2):
        response = client.get("/stats", headers=headers)
        assert response.json()["response_time_ms"] == {
            "window_size": 1000,
            "count": 1,
            "mean": 125.0,
            "p50": 125.0,
            "p95": 125.0,
            "p99": 125.0,
        }


def test_clear_history_keeps_timings(
    client: TestClient, headers: dict[str, str], db_session: MagicMock
) -> None:
    db_session.get.return_value.role = UserRole.ADMIN
    assert client.post("/forward", json={"text": "Привет!"}).status_code == 200
    assert client.delete("/history", headers=headers).status_code == 204

    data = client.get("/stats", headers=headers).json()
    assert data["predictions"]["total"] == 0
    assert data["response_time_ms"]["count"] == 1


def test_restart_resets_timings(app: FastAPI, headers: dict[str, str]) -> None:
    with TestClient(app) as client:
        assert client.post("/forward", json={"text": "Привет!"}).status_code == 200
        assert client.get("/stats", headers=headers).json()["response_time_ms"]["count"] == 1

    with TestClient(app) as client:
        assert client.get("/stats", headers=headers).json()["response_time_ms"]["count"] == 0


def test_response_time_percentiles() -> None:
    times = ResponseTimes()
    for value in (30.0, 10.0, 20.0):
        times.record(value)

    stats = times.stats()
    assert stats.count == 3
    assert stats.mean == pytest.approx(20.0)
    assert stats.p50 == pytest.approx(20.0)
    assert stats.p95 == pytest.approx(29.0)
    assert stats.p99 == pytest.approx(29.8)


def test_time_window_discards_oldest_value() -> None:
    times = ResponseTimes()
    times.record(5000.0)
    for _ in range(1000):
        times.record(1.0)

    stats = times.stats()
    assert stats.count == stats.window_size == 1000
    assert stats.mean == stats.p50 == stats.p95 == stats.p99 == 1.0


def test_stats_openapi() -> None:
    operation = create_app().openapi()["paths"]["/stats"]["get"]
    assert operation["security"] == [{"HTTPBearer": []}]
    assert {"200", "401", "503"} <= operation["responses"].keys()
    assert "requestBody" not in operation
