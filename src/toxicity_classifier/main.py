from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI

from toxicity_classifier.api.routers import predictions, service
from toxicity_classifier.config import DatabaseSettings, Settings
from toxicity_classifier.db.session import create_db_engine, create_session_factory
from toxicity_classifier.services.inference import ToxicityClassifier


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = Settings()
    db_settings = DatabaseSettings()
    classifier = ToxicityClassifier(
        settings.model_path,
        expected_sha256=settings.model_sha256,
    )
    classifier.predict("Проверка работы модели.")

    engine = create_db_engine(db_settings)
    app.state.session_factory = create_session_factory(engine)
    app.state.settings = settings
    app.state.classifier = classifier

    try:
        yield
    finally:
        engine.dispose()
        del app.state.classifier
        del app.state.settings
        del app.state.session_factory


app = FastAPI(
    title="Классификация токсичных комментариев",
    version=version("toxicity-classifier"),
    lifespan=lifespan,
)

app.include_router(service.router)
app.include_router(predictions.router)
