from datetime import UTC, datetime, timedelta
from secrets import token_urlsafe

import jwt
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from toxicity_classifier.config import AuthSettings
from toxicity_classifier.db.models import UserRecord
from toxicity_classifier.db.users import get_user_by_username

ALGORITHM = "HS256"
_password_hash = PasswordHash.recommended()
_dummy_hash = _password_hash.hash(token_urlsafe(32))


def hash_password(password: str) -> str:
    if len(password) < 15:
        raise ValueError("Пароль должен содержать минимум 15 символов.")
    if password.isspace():
        raise ValueError("Пароль не может состоять только из пробелов.")
    return _password_hash.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _password_hash.verify(password, password_hash)


def authenticate_user(session: Session, username: str, password: str) -> UserRecord | None:
    user = get_user_by_username(session, username)
    password_hash = user.password_hash if user is not None else _dummy_hash
    valid = verify_password(password, password_hash)
    if user is None or not user.is_active or not valid:
        return None
    return user


def create_access_token(user_id: int, settings: AuthSettings) -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {
            "sub": str(user_id),
            "iat": now,
            "exp": now + timedelta(minutes=settings.token_ttl_minutes),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )


def decode_access_token(token: str, settings: AuthSettings) -> int | None:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            options={"require": ["sub", "iat", "exp"]},
        )
        user_id = int(payload["sub"])
    except (jwt.InvalidTokenError, ValueError, TypeError, OverflowError):
        return None

    if user_id <= 0 or str(user_id) != payload["sub"]:
        return None
    return user_id
