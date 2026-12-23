from collections.abc import Iterator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from toxicity_classifier.main import app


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
