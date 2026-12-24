from collections.abc import Iterator

from fastapi import HTTPException, Request, status
from sqlalchemy import exc
from sqlalchemy.orm import Session, sessionmaker

from toxicity_classifier.config import Settings
from toxicity_classifier.services.inference import ToxicityClassifier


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
