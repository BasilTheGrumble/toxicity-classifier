from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session

from toxicity_classifier.api.dependencies import (
    get_classifier,
    get_current_user,
    get_session,
    get_settings,
    require_admin,
)
from toxicity_classifier.api.schemas import (
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
    HistoryItem,
    HistoryResponse,
)
from toxicity_classifier.config import Settings
from toxicity_classifier.db.predictions import (
    HistoryCategory,
    delete_predictions,
    list_predictions,
    save_prediction,
)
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


@router.get(
    "/history",
    summary="Получить историю предсказаний",
    description=(
        "Общая история для viewer и admin. Сначала выводятся новые записи. "
        "Без фильтра возвращаются все категории."
    ),
    dependencies=[Depends(get_current_user)],
    responses={
        401: {"model": ErrorResponse, "description": "Требуется действительный токен"},
        503: {"model": ErrorResponse, "description": "База данных недоступна"},
    },
)
def get_history(
    response: Response,
    session: Annotated[Session, Depends(get_session)],
    category: Annotated[
        HistoryCategory | None,
        Query(description="toxic - есть метки, neutral - нет меток, иначе поиск по метке"),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="Размер страницы")] = 20,
    offset: Annotated[int, Query(ge=0, description="Сколько записей пропустить")] = 0,
) -> HistoryResponse:
    total, records = list_predictions(session, category=category, limit=limit, offset=offset)
    items = [
        HistoryItem(
            id=record.id,
            created_at=record.created_at,
            text=record.text,
            model_version=record.model_version,
            is_toxic=bool(record.labels),
            labels=tuple(record.labels),
            probabilities=record.probabilities,
        )
        for record in records
    ]
    response.headers["Cache-Control"] = "no-store"
    return HistoryResponse(total=total, limit=limit, offset=offset, items=items)


async def validate_delete_request(request: Request) -> None:
    if request.query_params or await request.body():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Для очистки всей истории отправьте запрос без параметров и тела.",
        )


@router.delete(
    "/history",
    summary="Очистить историю предсказаний",
    description=(
        "Только для admin. Удаляет все предсказания без возможности восстановления "
        "через API. Фильтры и тело запроса не поддерживаются."
    ),
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    dependencies=[Depends(require_admin), Depends(validate_delete_request)],
    responses={
        400: {"model": ErrorResponse, "description": "Переданы параметры или тело запроса"},
        401: {"model": ErrorResponse, "description": "Требуется действительный токен"},
        403: {"model": ErrorResponse, "description": "Недостаточно прав"},
        503: {"model": ErrorResponse, "description": "База данных недоступна"},
    },
)
def delete_history(session: Annotated[Session, Depends(get_session)]) -> None:
    delete_predictions(session)
