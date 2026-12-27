from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from toxicity_classifier.api.dependencies import get_auth_settings, get_current_user, get_session
from toxicity_classifier.api.schemas import ErrorResponse, TokenRequest, TokenResponse, UserResponse
from toxicity_classifier.config import AuthSettings
from toxicity_classifier.db.models import UserRecord
from toxicity_classifier.services.auth import authenticate_user, create_access_token

router = APIRouter(tags=["Аутентификация"])


@router.post(
    "/token",
    summary="Получить токен доступа",
    responses={
        401: {"model": ErrorResponse, "description": "Неверный логин или пароль"},
        422: {"model": ErrorResponse, "description": "Некорректный запрос"},
        503: {"model": ErrorResponse, "description": "База данных недоступна"},
    },
)
def issue_token(
    payload: TokenRequest,
    response: Response,
    settings: Annotated[AuthSettings, Depends(get_auth_settings)],
    session: Annotated[Session, Depends(get_session)],
) -> TokenResponse:
    user = authenticate_user(session, payload.username, payload.password.get_secret_value())
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль",
            headers={"WWW-Authenticate": "Bearer"},
        )
    response.headers["Cache-Control"] = "no-store"
    return TokenResponse(access_token=create_access_token(user.id, settings))


@router.get(
    "/me",
    summary="Получить логин и роль текущего пользователя",
    responses={
        401: {"model": ErrorResponse, "description": "Требуется действительный токен"},
        503: {"model": ErrorResponse, "description": "База данных недоступна"},
    },
)
def get_me(user: Annotated[UserRecord, Depends(get_current_user)]) -> UserResponse:
    return UserResponse(username=user.username, role=user.role)
