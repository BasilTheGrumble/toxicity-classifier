import warnings
from collections.abc import Iterator
from getpass import GetPassWarning
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import Connection, Engine, create_engine, event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from toxicity_classifier.cli import main
from toxicity_classifier.db.models import UserRecord, UserRole
from toxicity_classifier.db.users import get_user_by_username
from toxicity_classifier.services.auth import verify_password

PASSWORD = "  Пароль для тестов  "
COMMAND = ["create-user", "--username", "alice", "--role"]


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Engine]:
    engine = create_engine(f"sqlite:///{tmp_path / 'users.db'}")
    UserRecord.metadata.tables["users"].create(engine)
    with (
        patch("toxicity_classifier.cli.DatabaseSettings"),
        patch("toxicity_classifier.cli.create_db_engine", return_value=engine),
    ):
        yield engine
    engine.dispose()


@pytest.mark.parametrize("role", list(UserRole))
def test_create_user(database: Engine, role: UserRole, capsys: pytest.CaptureFixture[str]) -> None:
    with patch("toxicity_classifier.cli.getpass", return_value=PASSWORD):
        assert main([*COMMAND, role.value]) == 0

    with Session(database) as session:
        user = get_user_by_username(session, "alice")
        assert user is not None
        assert user.role is role
        assert user.is_active
        assert user.password_hash.startswith("$argon2id$")
        assert verify_password(PASSWORD, user.password_hash)
        assert not verify_password(PASSWORD.strip(), user.password_hash)

        output = capsys.readouterr()
        assert PASSWORD not in output.out + output.err
        assert user.password_hash not in output.out + output.err


def test_duplicate_user(database: Engine) -> None:
    with patch("toxicity_classifier.cli.getpass", return_value=PASSWORD):
        assert main([*COMMAND, "viewer"]) == 0
    with patch("toxicity_classifier.cli.getpass", return_value="Другой тестовый пароль"):
        assert main([*COMMAND, "admin"]) == 1

    with Session(database) as session:
        user = get_user_by_username(session, "alice")
        assert user is not None
        assert user.role is UserRole.VIEWER
        assert verify_password(PASSWORD, user.password_hash)


@pytest.mark.parametrize(
    ("username", "role"),
    [("ab", "viewer"), ("a" * 33, "admin"), ("bad name", "admin"), ("alice", "owner")],
)
def test_invalid_arguments(username: str, role: str) -> None:
    with patch("toxicity_classifier.cli.getpass") as prompt, pytest.raises(SystemExit) as error:
        main(["create-user", "--username", username, "--role", role])

    assert error.value.code == 2
    prompt.assert_not_called()


@pytest.mark.parametrize(
    ("first", "second"),
    [("short", "short"), (" " * 15, " " * 15), (PASSWORD, "other")],
)
def test_invalid_password(first: str, second: str) -> None:
    with (
        patch("toxicity_classifier.cli.DatabaseSettings"),
        patch("toxicity_classifier.cli.getpass", side_effect=[first, second]),
        patch("toxicity_classifier.cli.create_db_engine") as create_engine_mock,
    ):
        assert main([*COMMAND, "viewer"]) == 1
        create_engine_mock.assert_not_called()


def test_hidden_input_unavailable() -> None:
    def unsafe_prompt(prompt: str) -> str:
        warnings.warn("No terminal", GetPassWarning, stacklevel=2)
        raise AssertionError("Открытый ввод пароля запрещён")

    with (
        patch("toxicity_classifier.cli.DatabaseSettings"),
        patch("toxicity_classifier.cli.getpass", side_effect=unsafe_prompt),
    ):
        assert main([*COMMAND, "viewer"]) == 1


def test_commit_failure(database: Engine, capsys: pytest.CaptureFixture[str]) -> None:
    def fail_commit(connection: Connection) -> None:
        raise SQLAlchemyError("private database details")

    event.listen(database, "commit", fail_commit)
    with patch("toxicity_classifier.cli.getpass", return_value=PASSWORD):
        assert main([*COMMAND, "viewer"]) == 1

    output = capsys.readouterr()
    assert not output.out
    assert "private database details" not in output.err
    with Session(database) as session:
        assert get_user_by_username(session, "alice") is None
