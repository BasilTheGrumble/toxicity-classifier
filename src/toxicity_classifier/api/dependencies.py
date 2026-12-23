from fastapi import HTTPException, Request, status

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
