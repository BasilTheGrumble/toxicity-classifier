import argparse
import re
import sys
import warnings
from getpass import GetPassWarning, getpass

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from toxicity_classifier.config import DatabaseSettings
from toxicity_classifier.db.models import UserRole
from toxicity_classifier.db.session import create_db_engine, create_session_factory
from toxicity_classifier.db.users import create_user
from toxicity_classifier.services.auth import hash_password


def parse_username(value: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_.-]{2,31}", value):
        raise argparse.ArgumentTypeError(
            "Логин должен начинаться с буквы и содержать от 3 до 32 символов из a-z, 0-9, _, . и -."
        )
    return value


def read_password() -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        password = getpass("Пароль: ")
        confirmation = getpass("Повторите пароль: ")

    if password != confirmation:
        raise ValueError("Пароли не совпадают.")
    return password


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Управление пользователями")
    commands = parser.add_subparsers(required=True)
    create = commands.add_parser("create-user", help="Создать пользователя")
    create.add_argument("--username", type=parse_username, required=True)
    create.add_argument("--role", type=UserRole, choices=list(UserRole), required=True)
    args = parser.parse_args(argv)

    try:
        settings = DatabaseSettings()
    except ValidationError:
        print("Проверьте настройки TOXICITY_DB_* в .env.", file=sys.stderr)
        return 1

    try:
        password_hash = hash_password(read_password())
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    except GetPassWarning:
        print("Скрытый ввод недоступен. Запустите команду в терминале.", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nСоздание пользователя отменено.", file=sys.stderr)
        return 1

    engine = create_db_engine(settings)
    try:
        factory = create_session_factory(engine)
        with factory.begin() as session:
            created = create_user(
                session,
                username=args.username,
                password_hash=password_hash,
                role=args.role,
            )
    except SQLAlchemyError:
        print("Ошибка базы данных. Проверьте подключение и миграции.", file=sys.stderr)
        return 1
    finally:
        engine.dispose()

    if not created:
        print("Пользователь с таким логином уже существует.", file=sys.stderr)
        return 1

    print(f"Создан пользователь {args.username} с ролью {args.role}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
