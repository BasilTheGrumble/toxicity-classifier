from typing import Annotated

from fastapi import APIRouter, Depends, status

from toxicity_classifier.api.dependencies import get_classifier
from toxicity_classifier.api.schemas import (
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
)
from toxicity_classifier.services.inference import ToxicityClassifier

router = APIRouter(tags=["Предсказания"])


@router.post(
    "/forward",
    summary="Определить типы токсичности комментария",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "Модель недоступна",
        }
    },
)
def forward(
    payload: ForwardRequest,
    classifier: Annotated[ToxicityClassifier, Depends(get_classifier)],
) -> ForwardResponse:
    prediction = classifier.predict(payload.text)
    return ForwardResponse(
        is_toxic=prediction.is_toxic,
        labels=prediction.labels,
        probabilities=prediction.probabilities,
    )
