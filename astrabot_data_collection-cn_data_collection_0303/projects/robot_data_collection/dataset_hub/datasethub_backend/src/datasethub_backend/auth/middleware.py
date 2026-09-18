from fastapi import HTTPException, status, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from .utils import verify_token
from .models import User


security = HTTPBearer(auto_error=False)


async def get_current_user_optional(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> User | None:
    """Get current user from JWT token, return None if no token or invalid (no database needed)."""
    if not credentials:
        return None

    try:
        token_data = verify_token(credentials.credentials)

        user = User(
            email=token_data.email,
            username=token_data.username,
            full_name=token_data.full_name,
        )
        return user
    except HTTPException:
        return None


async def require_auth(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> User:
    """Require authentication, raise 401 if not authenticated (no database needed)."""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        token_data = verify_token(credentials.credentials)

        user = User(
            email=token_data.email,
            username=token_data.username,
            full_name=token_data.full_name,
        )
        return user
    except HTTPException as e:
        if e.status_code == status.HTTP_401_UNAUTHORIZED:
            raise e
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token"
        )
