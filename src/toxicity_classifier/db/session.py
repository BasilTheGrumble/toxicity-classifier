from sqlalchemy import URL, Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from toxicity_classifier.config import DatabaseSettings


def create_db_engine(settings: DatabaseSettings) -> Engine:
    url = URL.create(
        drivername="postgresql+psycopg",
        username=settings.user,
        password=settings.password.get_secret_value(),
        host=settings.host,
        port=settings.port,
        database=settings.name,
    )
    return create_engine(url, pool_pre_ping=True)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)
