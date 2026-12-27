from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import exc
from sqlalchemy.orm import Session, sessionmaker

from toxicity_classifier.api.timing import ResponseTimes
from toxicity_classifier.config import AuthSettings, Settings
from toxicity_classifier.db.models import UserRecord, UserRole
from toxicity_classifier.db.users import get_user_by_id
from toxicity_classifier.services.auth import decode_access_token
from toxicity_classifier.services.inference import ToxicityClassifier

bearer = HTTPBearer(
    bearerFormat="JWT",
    description="Вставьте access_token из ответа POST /token без префикса Bearer.",
    auto_error=False,
)


async def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


async def get_classifier(request: Request) -> ToxicityClassifier:
    classifier: ToxicityClassifier | None = getattr(request.app.state, "classifier", None)

    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель недоступна",
        )

    return classifier


async def get_response_times(request: Request) -> ResponseTimes:
    response_times: ResponseTimes = request.app.state.response_times
    return response_times


def get_session(request: Request) -> Iterator[Session]:
    factory: sessionmaker[Session] = request.app.state.session_factory
    try:
        with factory() as session:
            yield session
    except (exc.InterfaceError, exc.OperationalError, exc.TimeoutError) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="База данных недоступна",
        ) from error


async def get_auth_settings(request: Request) -> AuthSettings:
    settings: AuthSettings = request.app.state.auth_settings
    return settings


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    settings: Annotated[AuthSettings, Depends(get_auth_settings)],
    session: Annotated[Session, Depends(get_session)],
) -> UserRecord:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Требуется действительный токен",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None:
        raise unauthorized

    user_id = decode_access_token(credentials.credentials, settings)
    if user_id is None:
        raise unauthorized

    user = get_user_by_id(session, user_id)
    if user is None or not user.is_active:
        raise unauthorized
    return user


def require_admin(user: Annotated[UserRecord, Depends(get_current_user)]) -> UserRecord:
    if user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Недостаточно прав",
        )
    return user
