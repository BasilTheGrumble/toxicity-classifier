from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from toxicity_classifier.api.dependencies import get_classifier, get_session, get_settings
from toxicity_classifier.api.schemas import (
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
)
from toxicity_classifier.config import Settings
from toxicity_classifier.db.predictions import save_prediction
from toxicity_classifier.services.inference import ToxicityClassifier

router = APIRouter(tags=["Предсказания"])


@router.post(
    "/forward",
    summary="Определить типы токсичности комментария",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "Модель или база данных недоступна",
        }
    },
)
def forward(
    payload: ForwardRequest,
    classifier: Annotated[ToxicityClassifier, Depends(get_classifier)],
    settings: Annotated[Settings, Depends(get_settings)],
    session: Annotated[Session, Depends(get_session)],
) -> ForwardResponse:
    prediction = classifier.predict(payload.text)
    response = ForwardResponse(
        is_toxic=prediction.is_toxic,
        labels=prediction.labels,
        probabilities=prediction.probabilities,
    )
    save_prediction(
        session,
        text=payload.text,
        model_version=settings.model_version,
        prediction=prediction,
    )
    return response
