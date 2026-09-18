from datetime import datetime, timedelta, timezone
from typing import Optional
from jose import JWTError, jwt
from fastapi import HTTPException, status
import os
from .models import TokenData

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30 * 24 * 60  # 30 days


# Get JWT secret key from Vault or generate one for local development
def _get_secret_key() -> str:
    """
    Get JWT secret key from Vault or environment variable.

    For production (multi-instance deployment), the key MUST be stored in Vault
    so all instances use the same key. For local development, we fall back to
    an environment variable or generate a random key with a warning.
    """
    # First try to get from Vault via config
    try:
        from ..config import get_config

        config = get_config()
        vault_key = config.get_jwt_secret_key()
        if vault_key:
            print(f"[AUTH] Loaded JWT secret key from Vault (length: {len(vault_key)})")
            return vault_key
    except Exception as e:
        print(f"[AUTH] Warning: Could not load JWT secret from Vault: {e}")

    # Fall back to environment variable
    env_key = os.getenv("JWT_SECRET_KEY")
    if env_key:
        print(
            f"[AUTH] Loaded JWT secret key from environment variable (length: {len(env_key)})"
        )
        print(
            "[AUTH] WARNING: Using JWT_SECRET_KEY from environment. For multi-instance deployment, store in Vault!"
        )
        return env_key

    raise RuntimeError("No JWT secret key found in Vault or environment variable.")


SECRET_KEY = _get_secret_key()


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a JWT access token."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(
            minutes=ACCESS_TOKEN_EXPIRE_MINUTES
        )

    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def verify_token(token: str) -> TokenData:
    """Verify and decode a JWT token, extracting all user info."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        username: str = payload.get("username")
        full_name: Optional[str] = payload.get("full_name")

        if email is None or username is None:
            raise credentials_exception

        token_data = TokenData(email=email, username=username, full_name=full_name)
    except JWTError:
        raise credentials_exception

    return token_data
