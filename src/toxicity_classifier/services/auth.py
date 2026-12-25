from pwdlib import PasswordHash

_password_hash = PasswordHash.recommended()


def hash_password(password: str) -> str:
    if len(password) < 15:
        raise ValueError("Пароль должен содержать минимум 15 символов.")
    if password.isspace():
        raise ValueError("Пароль не может состоять только из пробелов.")
    return _password_hash.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _password_hash.verify(password, password_hash)
