from typing import Literal

from pydantic import BaseModel, Field


class InfoResponse(BaseModel):
    description: str = Field(description="Назначение сервиса")
    model_name: str = Field(description="Метод классификации")
    model_version: str = Field(description="Версия загруженной модели")
    labels: tuple[str, ...] = Field(description="Поддерживаемые типы нарушений")


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ErrorResponse(BaseModel):
    detail: str = Field(description="Описание ошибки")
