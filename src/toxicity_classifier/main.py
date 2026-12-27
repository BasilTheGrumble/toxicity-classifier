from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version
from time import perf_counter

from fastapi import FastAPI, Request, Response, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from toxicity_classifier.api.routers import auth, predictions, service
from toxicity_classifier.api.timing import ResponseTimes
from toxicity_classifier.config import AuthSettings, DatabaseSettings, Settings
from toxicity_classifier.db.session import create_db_engine, create_session_factory
from toxicity_classifier.services.inference import ToxicityClassifier


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = Settings()
    db_settings = DatabaseSettings()
    auth_settings = AuthSettings()
    classifier = ToxicityClassifier(
        settings.model_path,
        expected_sha256=settings.model_sha256,
    )
    classifier.predict("Проверка работы модели.")

    engine = create_db_engine(db_settings)
    app.state.session_factory = create_session_factory(engine)
    app.state.settings = settings
    app.state.auth_settings = auth_settings
    app.state.classifier = classifier
    app.state.response_times = ResponseTimes()

    try:
        yield
    finally:
        engine.dispose()
        del app.state.response_times
        del app.state.classifier
        del app.state.auth_settings
        del app.state.settings
        del app.state.session_factory


def create_app() -> FastAPI:
    app = FastAPI(
        title="Классификация токсичных комментариев",
        version=version("toxicity-classifier"),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def measure_forward_time(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started_at = perf_counter()
        response = await call_next(request)
        if (
            response.status_code == status.HTTP_200_OK
            and request.scope.get("endpoint") is predictions.forward
        ):
            elapsed_ms = (perf_counter() - started_at) * 1000
            response_times: ResponseTimes = request.app.state.response_times
            response_times.record(elapsed_ms)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> Response:
        if request.scope.get("endpoint") is auth.issue_token:
            return JSONResponse(status_code=422, content={"detail": "Некорректный запрос токена"})
        return await request_validation_exception_handler(request, exc)

    app.include_router(service.router)
    app.include_router(predictions.router)
    app.include_router(auth.router)
    return app


app = create_app()
