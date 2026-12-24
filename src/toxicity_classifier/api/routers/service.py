from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from toxicity_classifier.api.dependencies import get_classifier, get_session, get_settings
from toxicity_classifier.api.schemas import ErrorResponse, HealthResponse, InfoResponse
from toxicity_classifier.config import Settings
from toxicity_classifier.db.predictions import check_predictions_table
from toxicity_classifier.services.inference import TARGETS

router = APIRouter(tags=["Сервис"])


@router.get("/info", summary="Сведения о сервисе и модели")
async def get_info(settings: Annotated[Settings, Depends(get_settings)]) -> InfoResponse:
    return InfoResponse(
        description=(
            "Сервис определяет типы токсичности комментариев на русском языке. "
            "Один комментарий может получить несколько меток. "
            "Если ни одна метка не сработала, комментарий считается нейтральным."
        ),
        model_name="TF-IDF + Logistic Regression",
        model_version=settings.model_version,
        labels=TARGETS,
    )


@router.get(
    "/health",
    summary="Проверка готовности сервиса",
    dependencies=[Depends(get_classifier)],
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "Модель или база данных недоступна",
        }
    },
)
def get_health(session: Annotated[Session, Depends(get_session)]) -> HealthResponse:
    try:
        check_predictions_table(session)
    except ProgrammingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Таблица предсказаний недоступна",
        ) from exc

    return HealthResponse(status="ok")
