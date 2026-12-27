from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from toxicity_classifier.db.models import PredictionRecord
from toxicity_classifier.services.inference import Prediction


class HistoryCategory(StrEnum):
    TOXIC = "toxic"
    NEUTRAL = "neutral"
    INSULT = "insult"
    THREAT = "threat"
    OBSCENITY = "obscenity"


@dataclass(frozen=True)
class PredictionCounts:
    total: int
    toxic: int
    neutral: int
    insult: int
    threat: int
    obscenity: int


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


def list_predictions(
    session: Session,
    *,
    category: HistoryCategory | None,
    limit: int,
    offset: int,
) -> tuple[int, Sequence[PredictionRecord]]:
    query = select(PredictionRecord)

    if category is HistoryCategory.TOXIC:
        query = query.where(func.cardinality(PredictionRecord.labels) > 0)
    elif category is HistoryCategory.NEUTRAL:
        query = query.where(func.cardinality(PredictionRecord.labels) == 0)
    elif category is not None:
        query = query.where(PredictionRecord.labels.contains([category.value]))

    count_query = select(func.count()).select_from(query.subquery())
    total = session.execute(count_query).scalar_one()
    if offset >= total:
        return total, []

    page = (
        query.order_by(PredictionRecord.created_at.desc(), PredictionRecord.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return total, session.scalars(page).all()


def delete_predictions(session: Session) -> None:
    session.execute(delete(PredictionRecord))
    session.commit()


def get_prediction_counts(session: Session) -> PredictionCounts:
    labels = PredictionRecord.labels
    query = select(
        func.count().label("total"),
        func.count().filter(func.cardinality(labels) > 0).label("toxic"),
        func.count().filter(func.cardinality(labels) == 0).label("neutral"),
        func.count().filter(labels.contains(["insult"])).label("insult"),
        func.count().filter(labels.contains(["threat"])).label("threat"),
        func.count().filter(labels.contains(["obscenity"])).label("obscenity"),
    ).select_from(PredictionRecord)
    return PredictionCounts(**session.execute(query).mappings().one())
