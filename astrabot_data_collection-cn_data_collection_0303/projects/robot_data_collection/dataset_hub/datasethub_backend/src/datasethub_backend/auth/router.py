from fastapi import APIRouter, HTTPException, Depends, status, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import RedirectResponse
from datetime import timedelta, datetime
from typing import Optional
import secrets
import json
import base64
from .models import User
from .utils import (
    create_access_token,
    verify_token,
    ACCESS_TOKEN_EXPIRE_MINUTES,
)
from .sso import AuthentikSSO
from ..config import get_config


auth_router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])
security = HTTPBearer()

# Store state for SSO flow (in production, use Redis or similar)
sso_states: dict = {}


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> User:
    """Get current authenticated user from JWT token (no database needed)."""
    token_data = verify_token(credentials.credentials)

    user = User(
        email=token_data.email,
        username=token_data.username,
        full_name=token_data.full_name,
    )
    return user


@auth_router.get("/profile", response_model=User)
async def get_profile(current_user: User = Depends(get_current_user)):
    """Get current user profile."""
    return current_user


@auth_router.post("/verify")
async def verify_access_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    """Verify if access token is valid."""
    try:
        token_data = verify_token(credentials.credentials)
        return {"valid": True, "email": token_data.email}
    except HTTPException:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token"
        )


def get_sso_client() -> AuthentikSSO:
    """Create and return an AuthentikSSO client with current configuration."""
    config = get_config()

    # Get SSO credentials from Vault or environment
    sso_creds = config.get_sso_credentials()

    if not sso_creds.get("client_id") or not sso_creds.get("client_secret"):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="SSO is not configured. Please set SSO credentials in Vault or environment variables.",
        )

    return AuthentikSSO(
        client_id=sso_creds["client_id"],
        client_secret=sso_creds["client_secret"],
        redirect_uri=config.sso_redirect_uri,
        authorize_url=config.sso_authorize_url,
        token_url=config.sso_token_url,
        userinfo_url=config.sso_userinfo_url,
        issuer=config.sso_issuer,
        jwks_url=config.sso_jwks_url,
        allow_insecure_http=True,  # Set to False in production
    )


@auth_router.get("/sso/login")
async def sso_login(request: Request):
    """Initiate SSO login flow with Authentik."""
    try:
        sso_client = get_sso_client()

        # Generate a secure state token
        state = secrets.token_urlsafe(32)
        sso_states[state] = {"timestamp": datetime.now()}

        # Get the authorization URL
        auth_url = await sso_client.get_login_url(state=state)

        return {"auth_url": auth_url}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to initiate SSO login: {str(e)}",
        )


@auth_router.get("/sso/callback")
async def sso_callback(
    code: str,
    state: Optional[str] = None,
):
    """Handle SSO callback from Authentik and redirect to frontend (no database needed)."""
    config = get_config()
    frontend_url = config.frontend_url

    try:
        # Verify state if provided
        if state and state not in sso_states:
            return RedirectResponse(
                url=f"{frontend_url}/auth?error=invalid_state",
                status_code=status.HTTP_302_FOUND,
            )

        # Clean up state
        if state:
            del sso_states[state]

        sso_client = get_sso_client()

        # Process the login and get user info from SSO
        sso_user = await sso_client.process_login(code)

        # Extract user info from SSO response
        username = sso_user.email.split("@")[0]  # Use email prefix as username
        full_name = (
            sso_user.display_name
            or f"{sso_user.first_name} {sso_user.last_name}".strip()
            or username
        )

        # Create access token with all user info embedded
        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={
                "sub": sso_user.email,
                "username": username,
                "full_name": full_name,
            },
            expires_delta=access_token_expires,
        )

        # Redirect to frontend with token and user info in URL fragment
        # Using fragment (#) instead of query (?) for security - fragments aren't sent to server

        # Create user object for frontend
        user_data = {
            "email": sso_user.email,
            "username": username,
            "full_name": full_name,
        }

        # Encode the data to pass in URL
        auth_data = {"token": access_token, "user": user_data}
        encoded_data = (
            base64.urlsafe_b64encode(json.dumps(auth_data).encode())
            .decode()
            .rstrip("=")
        )

        # Redirect to frontend with auth data
        return RedirectResponse(
            url=f"{frontend_url}/auth/callback#auth={encoded_data}",
            status_code=status.HTTP_302_FOUND,
        )

    except Exception as e:
        # On any error, redirect to frontend with error message
        error_message = (
            str(e) if isinstance(e, HTTPException) else "Authentication failed"
        )
        return RedirectResponse(
            url=f"{frontend_url}/auth?error={error_message}",
            status_code=status.HTTP_302_FOUND,
        )


@auth_router.post("/logout")
async def logout():
    """
    Logout endpoint for SSO.
    Note: Actual logout is handled client-side by clearing the token.
    This endpoint can be extended to handle SSO logout if needed.
    """
    return {"message": "Logged out successfully"}
