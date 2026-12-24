from collections.abc import Iterator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from toxicity_classifier.main import app
from toxicity_classifier.services.inference import Prediction


@pytest.fixture
def client() -> Iterator[TestClient]:
    with (
        patch("toxicity_classifier.main.ToxicityClassifier", autospec=True),
        TestClient(app) as test_client,
    ):
        yield test_client


def test_info(client: TestClient) -> None:
    response = client.get("/info")

    assert response.status_code == 200
    data = response.json()
    assert data["description"].strip()
    assert data["model_name"] == "TF-IDF + Logistic Regression"
    assert data["model_version"] == app.state.settings.model_version
    assert data["labels"] == ["insult", "threat", "obscenity"]


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_without_classifier(client: TestClient) -> None:
    with patch.object(app.state, "classifier", None):
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Модель недоступна"}


def test_forward(client: TestClient) -> None:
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
def test_forward_invalid_input(client: TestClient, payload: dict[str, object]) -> None:
    with patch.object(app.state.classifier, "predict") as predict:
        response = client.post("/forward", json=payload)

    assert response.status_code == 422
    predict.assert_not_called()
