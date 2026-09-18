from pydantic import BaseModel, EmailStr
from typing import Optional


class User(BaseModel):
    """User model with all information stored in JWT token."""

    email: EmailStr
    username: str
    full_name: Optional[str] = None


class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    """Data stored in JWT token."""

    email: str
    username: str
    full_name: Optional[str] = None
