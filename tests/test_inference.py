from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from toxicity_classifier.services.inference import ToxicityClassifier

TEXT = "  Тестовый комментарий!  "


@dataclass
class FakePipeline:
    scores: list[list[float]]

    def predict_proba(self, frame: pd.DataFrame) -> NDArray[np.float64]:
        assert list(frame.columns) == ["text"]
        assert frame["text"].tolist() == [TEXT]
        return np.asarray(self.scores, dtype=np.float64)


@pytest.fixture
def bundle() -> dict[str, object]:
    return {
        "pipeline": FakePipeline([[0.1, 0.2, 0.3]]),
        "targets": ["insult", "threat", "obscenity"],
        "thresholds": np.array([0.3, 0.6, 0.8]),
    }


def load_classifier(tmp_path: Path, bundle: dict[str, object]) -> ToxicityClassifier:
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path, compress=3)
    checksum = sha256(path.read_bytes()).hexdigest()
    return ToxicityClassifier(path, expected_sha256=checksum)


@pytest.mark.parametrize(
    ("scores", "expected_labels"),
    [
        ([0.0, 0.1, 0.7], ()),
        ([0.4, 0.2, 0.1], ("insult",)),
        ([0.299999, 0.6, 0.9], ("threat", "obscenity")),
        ([1.0, 1.0, 1.0], ("insult", "threat", "obscenity")),
    ],
)
def test_predict(
    tmp_path: Path,
    bundle: dict[str, object],
    scores: list[float],
    expected_labels: tuple[str, ...],
) -> None:
    bundle["pipeline"] = FakePipeline([scores])
    classifier = load_classifier(tmp_path, bundle)

    result = classifier.predict(TEXT)

    assert result.labels == expected_labels
    assert result.is_toxic is bool(expected_labels)
    assert result.probabilities == {
        "insult": scores[0],
        "threat": scores[1],
        "obscenity": scores[2],
    }


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_empty_text(tmp_path: Path, bundle: dict[str, object], text: str) -> None:
    classifier = load_classifier(tmp_path, bundle)

    with pytest.raises(ValueError, match="пустым"):
        classifier.predict(text)


def test_wrong_checksum(tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    path.write_bytes(b"invalid model")

    with patch.object(joblib, "load") as load:
        with pytest.raises(ValueError, match="Контрольная сумма"):
            ToxicityClassifier(path, expected_sha256="0" * 64)

        load.assert_not_called()


@pytest.mark.parametrize("key", ["pipeline", "targets", "thresholds"])
def test_missing_key(tmp_path: Path, bundle: dict[str, object], key: str) -> None:
    del bundle[key]

    with pytest.raises(ValueError, match="содержимое"):
        load_classifier(tmp_path, bundle)


def test_wrong_target_order(tmp_path: Path, bundle: dict[str, object]) -> None:
    bundle["targets"] = ["threat", "insult", "obscenity"]

    with pytest.raises(ValueError, match="порядок меток"):
        load_classifier(tmp_path, bundle)


@pytest.mark.parametrize(
    "thresholds",
    [
        [0.3, 0.6],
        [-0.1, 0.6, 0.8],
        [0.3, 1.1, 0.8],
        [0.3, 0.6, np.nan],
    ],
)
def test_invalid_thresholds(
    tmp_path: Path, bundle: dict[str, object], thresholds: list[float]
) -> None:
    bundle["thresholds"] = np.array(thresholds)

    with pytest.raises(ValueError, match="пороги"):
        load_classifier(tmp_path, bundle)


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        ([[0.1, 0.2]], "форма"),
        ([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], "форма"),
        ([[-0.1, 0.2, 0.3]], "вероятность"),
        ([[0.1, 1.1, 0.3]], "вероятность"),
        ([[0.1, 0.2, np.nan]], "вероятность"),
    ],
)
def test_invalid_scores(
    tmp_path: Path, bundle: dict[str, object], scores: list[list[float]], message: str
) -> None:
    bundle["pipeline"] = FakePipeline(scores)
    classifier = load_classifier(tmp_path, bundle)

    with pytest.raises(ValueError, match=message):
        classifier.predict(TEXT)
