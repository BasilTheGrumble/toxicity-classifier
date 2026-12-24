from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI

from toxicity_classifier.api.routers import predictions, service
from toxicity_classifier.config import Settings
from toxicity_classifier.services.inference import ToxicityClassifier


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = Settings()
    classifier = ToxicityClassifier(
        settings.model_path,
        expected_sha256=settings.model_sha256,
    )
    classifier.predict("Проверка работы модели.")

    app.state.settings = settings
    app.state.classifier = classifier

    try:
        yield
    finally:
        del app.state.classifier
        del app.state.settings


app = FastAPI(
    title="Классификация токсичных комментариев",
    version=version("toxicity-classifier"),
    lifespan=lifespan,
)

app.include_router(service.router)
app.include_router(predictions.router)
