from secrets import token_hex

import pytest


@pytest.fixture(autouse=True)
def auth_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOXICITY_AUTH_JWT_SECRET", token_hex(32))
    monkeypatch.setenv("TOXICITY_AUTH_TOKEN_TTL_MINUTES", "30")
