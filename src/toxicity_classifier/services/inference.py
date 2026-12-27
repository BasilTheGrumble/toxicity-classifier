from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

TARGETS = ("insult", "threat", "obscenity")


@dataclass
class Prediction:
    labels: tuple[str, ...]
    probabilities: dict[str, float]

    @property
    def is_toxic(self) -> bool:
        return bool(self.labels)


class ToxicityClassifier:
    def __init__(self, model_path: Path, *, expected_sha256: str) -> None:
        data = model_path.read_bytes()
        if sha256(data).hexdigest() != expected_sha256:
            raise ValueError("Контрольная сумма модели не совпадает")

        bundle = joblib.load(BytesIO(data))
        required = {"pipeline", "targets", "thresholds"}
        if not isinstance(bundle, dict) or not required.issubset(bundle):
            raise ValueError("Некорректное содержимое файла модели")

        if tuple(bundle["targets"]) != TARGETS:
            raise ValueError("Неожиданные метки или порядок меток")

        thresholds = np.asarray(bundle["thresholds"], dtype=float)
        if thresholds.shape != (len(TARGETS),) or not all(0 <= t <= 1 for t in thresholds):
            raise ValueError("Некорректные пороги модели")

        self._thresholds = thresholds
        self._pipeline = bundle["pipeline"]

    def predict(self, text: str) -> Prediction:
        if not text.strip():
            raise ValueError("Комментарий не должен быть пустым")

        frame = pd.DataFrame({"text": [text]})
        scores = self._pipeline.predict_proba(frame)
        if scores.shape != (1, len(TARGETS)):
            raise ValueError("Неожиданная форма ответа модели")

        probabilities: dict[str, float] = {}
        labels: list[str] = []

        for label, score, threshold in zip(TARGETS, scores[0], self._thresholds, strict=True):
            probability = float(score)
            if not 0 <= probability <= 1:
                raise ValueError("Некорректная вероятность")

            probabilities[label] = probability
            if probability >= threshold:
                labels.append(label)

        return Prediction(labels=tuple(labels), probabilities=probabilities)
