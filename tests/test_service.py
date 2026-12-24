from collections.abc import Iterator
from contextlib import nullcontext
from unittest.mock import MagicMock, create_autospec, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import Session

from toxicity_classifier.db.models import PredictionRecord
from toxicity_classifier.main import app
from toxicity_classifier.services.inference import Prediction


@pytest.fixture
def db_session() -> MagicMock:
    return create_autospec(Session, instance=True)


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
        TestClient(app) as test_client,
    ):
        app.state.classifier.predict.return_value = Prediction(
            labels=(),
            probabilities={"insult": 0.01, "threat": 0.01, "obscenity": 0.01},
        )
        yield test_client


def test_info(client: TestClient) -> None:
    response = client.get("/info")

    assert response.status_code == 200
    data = response.json()
    assert data["description"].strip()
    assert data["model_name"] == "TF-IDF + Logistic Regression"
    assert data["model_version"] == app.state.settings.model_version
    assert data["labels"] == ["insult", "threat", "obscenity"]


def test_health(client: TestClient, db_session: MagicMock) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    db_session.execute.assert_called_once()


def test_health_without_classifier(client: TestClient) -> None:
    with patch.object(app.state, "classifier", None):
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Модель недоступна"}


def test_health_without_database(client: TestClient, db_session: MagicMock) -> None:
    db_session.execute.side_effect = OperationalError(None, None, Exception("offline"))

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "База данных недоступна"}


def test_health_without_table(client: TestClient, db_session: MagicMock) -> None:
    db_session.execute.side_effect = ProgrammingError(None, None, Exception("missing table"))

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Таблица предсказаний недоступна"}


def test_forward(client: TestClient, db_session: MagicMock) -> None:
    text = "  Ты идиот, я тебя убью.  "
    probabilities = {"insult": 0.4, "threat": 0.8, "obscenity": 0.01}

    with patch.object(app.state.classifier, "predict") as predict:
        predict.return_value = Prediction(
            labels=("insult", "threat"),
            probabilities=probabilities,
        )
        response = client.post("/forward", json={"text": text})

    predict.assert_called_once_with(text)
    assert response.status_code == 200
    assert response.json() == {
        "is_toxic": True,
        "labels": ["insult", "threat"],
        "probabilities": probabilities,
    }
    db_session.add.assert_called_once()
    record = db_session.add.call_args.args[0]
    assert isinstance(record, PredictionRecord)
    assert record.text == text
    assert record.model_version == app.state.settings.model_version
    assert record.labels == ["insult", "threat"]
    assert record.probabilities == probabilities
    db_session.commit.assert_called_once_with()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": ""},
        {"text": " \t\n"},
        {"text": None},
        {"text": 42},
        {"text": "\x1c"},
        {"text": "тест\x00текст"},
    ],
)
def test_forward_invalid_input(
    client: TestClient, db_session: MagicMock, payload: dict[str, object]
) -> None:
    with patch.object(app.state.classifier, "predict") as predict:
        response = client.post("/forward", json=payload)

    assert response.status_code == 422
    predict.assert_not_called()
    db_session.add.assert_not_called()
    db_session.commit.assert_not_called()


def test_forward_neutral(client: TestClient, db_session: MagicMock) -> None:
    response = client.post("/forward", json={"text": "Спасибо!"})

    assert response.status_code == 200
    assert response.json()["is_toxic"] is False
    db_session.add.assert_called_once()
    assert db_session.add.call_args.args[0].labels == []
    db_session.commit.assert_called_once_with()


def test_forward_commit_failure(client: TestClient, db_session: MagicMock) -> None:
    db_session.commit.side_effect = OperationalError(None, None, Exception("offline"))

    response = client.post("/forward", json={"text": "Спасибо!"})

    assert response.status_code == 503
    assert response.json() == {"detail": "База данных недоступна"}
