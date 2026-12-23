from typing import Annotated

from fastapi import APIRouter, Depends, status

from toxicity_classifier.api.dependencies import get_classifier, get_settings
from toxicity_classifier.api.schemas import ErrorResponse, HealthResponse, InfoResponse
from toxicity_classifier.config import Settings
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
            "description": "Модель недоступна",
        }
    },
)
async def get_health() -> HealthResponse:
    return HealthResponse(status="ok")
