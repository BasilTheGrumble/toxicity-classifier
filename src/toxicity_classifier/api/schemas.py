from typing import Literal

from pydantic import BaseModel, Field, field_validator


class InfoResponse(BaseModel):
    description: str = Field(description="Назначение сервиса")
    model_name: str = Field(description="Метод классификации")
    model_version: str = Field(description="Версия загруженной модели")
    labels: tuple[str, ...] = Field(description="Поддерживаемые типы нарушений")


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ErrorResponse(BaseModel):
    detail: str = Field(description="Описание ошибки")


class ForwardRequest(BaseModel):
    text: str = Field(
        min_length=1,
        description="Комментарий хотя бы с одним непробельным символом",
        examples=["Ты идиот."],
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Комментарий не должен быть пустым")
        if "\x00" in value:
            raise ValueError("Комментарий содержит нулевой символ")
        return value


class ForwardResponse(BaseModel):
    is_toxic: bool = Field(description="Обнаружен хотя бы один тип токсичности")
    labels: tuple[str, ...] = Field(description="Метки, прошедшие порог классификации")
    probabilities: dict[str, float] = Field(description="Вероятности по всем меткам")
