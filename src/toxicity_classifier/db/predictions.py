from sqlalchemy import select
from sqlalchemy.orm import Session

from toxicity_classifier.db.models import PredictionRecord
from toxicity_classifier.services.inference import Prediction


def check_predictions_table(session: Session) -> None:
    session.execute(select(PredictionRecord).limit(0))


def save_prediction(
    session: Session,
    *,
    text: str,
    model_version: str,
    prediction: Prediction,
) -> None:
    record = PredictionRecord(
        text=text,
        model_version=model_version,
        labels=list(prediction.labels),
        probabilities=prediction.probabilities,
    )
    session.add(record)
    session.commit()
