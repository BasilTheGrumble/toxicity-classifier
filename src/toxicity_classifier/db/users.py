from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from toxicity_classifier.db.models import UserRecord, UserRole


def get_user_by_id(session: Session, user_id: int) -> UserRecord | None:
    return session.get(UserRecord, user_id)


def get_user_by_username(session: Session, username: str) -> UserRecord | None:
    return session.scalar(select(UserRecord).where(UserRecord.username == username))


def create_user(
    session: Session,
    *,
    username: str,
    password_hash: str,
    role: UserRole,
) -> bool:
    statement = (
        insert(UserRecord)
        .values(username=username, password_hash=password_hash, role=role)
        .on_conflict_do_nothing(index_elements=[UserRecord.username])
        .returning(UserRecord.id)
    )
    return session.scalar(statement) is not None
