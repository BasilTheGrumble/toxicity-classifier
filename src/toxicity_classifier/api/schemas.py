from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from toxicity_classifier.db.models import UserRole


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


class HistoryItem(ForwardResponse):
    id: int = Field(description="Идентификатор предсказания")
    created_at: datetime = Field(description="Дата и время предсказания")
    text: str = Field(description="Исходный комментарий")
    model_version: str = Field(description="Версия модели при обработке комментария")


class HistoryResponse(BaseModel):
    total: int = Field(description="Количество записей после фильтрации до пагинации")
    limit: int = Field(description="Максимальное количество записей на странице")
    offset: int = Field(description="Количество пропускаемых записей")
    items: list[HistoryItem] = Field(description="Предсказания от новых к старым")


class TokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=32, pattern=r"^[^\x00]+$")
    password: SecretStr = Field(min_length=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class UserResponse(BaseModel):
    username: str
    role: UserRole
