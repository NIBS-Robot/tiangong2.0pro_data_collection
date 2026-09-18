"""Custom Authentik OIDC provider for FastAPI SSO."""

from typing import Dict, Any, Optional
from fastapi import HTTPException
from fastapi_sso.sso.base import SSOBase
from httpx import AsyncClient
from dataclasses import dataclass
from urllib.parse import quote


@dataclass
class SSOLoginProtocol:
    """SSO login data returned after successful authentication."""

    id: str
    email: str
    first_name: str = ""
    last_name: str = ""
    display_name: str = ""
    picture: Optional[str] = None
    provider: str = "authentik"
    access_token: str = ""


class AuthentikSSO(SSOBase):
    """Custom Authentik OIDC provider for SSO authentication."""

    provider = "authentik"
    base_url = ""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        redirect_uri: str,
        authorize_url: str,
        token_url: str,
        userinfo_url: str,
        issuer: str,
        jwks_url: str,
        allow_insecure_http: bool = False,
        use_state: bool = True,
        scope: list[str] = None,
    ):
        self.authorize_url = authorize_url
        self.token_url = token_url
        self.userinfo_url = userinfo_url
        self.issuer = issuer
        self.jwks_url = jwks_url
        self.use_state = use_state
        self.scope = scope or ["openid", "email", "profile"]

        super().__init__(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri,
            allow_insecure_http=allow_insecure_http,
        )

    async def get_discovery_document(self) -> Dict[str, Any]:
        """Get the OIDC discovery document from Authentik."""
        discovery_url = f"{self.issuer}.well-known/openid-configuration"
        async with AsyncClient() as client:
            response = await client.get(discovery_url)
            if response.status_code != 200:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to fetch discovery document: {response.text}",
                )
            return response.json()

    async def get_login_url(
        self,
        redirect_uri: Optional[str] = None,
        state: Optional[str] = None,
        scope: Optional[list[str]] = None,
    ) -> str:
        """Generate the authorization URL for Authentik login."""
        params = {
            "client_id": self.client_id,
            "redirect_uri": quote(redirect_uri or self.redirect_uri, safe=""),
            "response_type": "code",
            "scope": quote(" ".join(scope if scope else self.scope), safe=""),
        }

        if self.use_state and state:
            params["state"] = state

        # Build query string
        query = "&".join(f"{k}={v}" for k, v in params.items())
        return f"{self.authorize_url}?{query}"

    async def exchange_code_for_token(
        self,
        code: str,
        redirect_uri: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Exchange authorization code for access token."""
        data = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "code": code,
            "redirect_uri": redirect_uri or self.redirect_uri,
            "grant_type": "authorization_code",
        }

        async with AsyncClient() as client:
            response = await client.post(
                self.token_url,
                data=data,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )

            if response.status_code != 200:
                raise HTTPException(
                    status_code=401,
                    detail=f"Failed to exchange code for token: {response.text}",
                )

            return response.json()

    async def get_user_info(self, access_token: str) -> Dict[str, Any]:
        """Fetch user information from Authentik using the access token."""
        headers = {"Authorization": f"Bearer {access_token}"}

        async with AsyncClient() as client:
            response = await client.get(self.userinfo_url, headers=headers)

            if response.status_code != 200:
                raise HTTPException(
                    status_code=401,
                    detail=f"Failed to fetch user info: {response.text}",
                )

            return response.json()

    async def process_login(
        self,
        code: str,
        redirect_uri: Optional[str] = None,
    ) -> SSOLoginProtocol:
        """Process the login flow and return user information."""
        # Exchange code for token
        token_response = await self.exchange_code_for_token(code, redirect_uri)
        access_token = token_response.get("access_token")

        if not access_token:
            raise HTTPException(
                status_code=401, detail="No access token received from Authentik"
            )

        # Get user info
        user_info = await self.get_user_info(access_token)

        # Create SSOLoginProtocol response
        return SSOLoginProtocol(
            id=user_info.get("sub", user_info.get("email")),
            email=user_info.get("email"),
            first_name=user_info.get("given_name", ""),
            last_name=user_info.get("family_name", ""),
            display_name=user_info.get("name", user_info.get("email")),
            picture=user_info.get("picture"),
            provider=self.provider,
            access_token=access_token,
        )
