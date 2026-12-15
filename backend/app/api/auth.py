from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.security import CurrentUser, create_token
from app.core.users import DEMO_USERS, User

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: User


@router.post("/login")
def login(
    body: LoginRequest, settings: Annotated[Settings, Depends(get_settings)]
) -> LoginResponse:
    """Demo login: username only, no password."""
    user = DEMO_USERS.get(body.username)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unknown user")
    return LoginResponse(access_token=create_token(user, settings), user=user)


@router.get("/me")
def me(user: CurrentUser) -> User:
    return user
