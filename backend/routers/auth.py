"""Authentication, registration, refresh tokens, logout, and user profile routes."""

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.dependencies import get_current_user
from core.security import (
    create_access_token,
    create_refresh_token,
    hash_password,
    hash_token,
    verify_password,
)
from database.session import get_db
from models.entities import RefreshToken, User, Workspace, WorkspaceMember
from services.audit import log_audit

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    full_name: str = Field(min_length=1, max_length=150)
    password: str = Field(min_length=8, max_length=128)
    preferred_language: str = Field(default="auto", max_length=16)


class LoginRequest(BaseModel):
    email: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=1, max_length=150)
    preferred_language: Optional[str] = Field(default=None, max_length=16)


def _user_dict(u: User) -> dict:
    return {
        "id": u.id,
        "email": u.email,
        "full_name": u.full_name,
        "role": u.role,
        "preferred_language": u.preferred_language,
        "is_active": u.is_active,
        "created_at": u.created_at.isoformat() if u.created_at else None,
    }


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    email = req.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please provide a valid email address.")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    is_first_user = db.query(User).count() == 0
    user = User(
        email=email,
        full_name=req.full_name.strip(),
        password_hash=hash_password(req.password),
        role="admin" if is_first_user else "user",
        preferred_language=req.preferred_language,
    )
    db.add(user)
    db.flush()

    # Create a default personal workspace for the new user
    ws = Workspace(
        name=f"{user.full_name}'s Workspace",
        description="Personal multilingual knowledge workspace",
        owner_id=user.id,
    )
    db.add(ws)
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role="owner"))

    access = create_access_token(user.id, user.email, user.role)
    raw_refresh, refresh_hash, refresh_exp = create_refresh_token(user.id)
    db.add(RefreshToken(user_id=user.id, token_hash=refresh_hash, expires_at=refresh_exp))
    log_audit(db, action="auth.register", resource_type="user", user_id=user.id, resource_id=user.id)
    db.commit()
    db.refresh(user)
    return {
        "access_token": access,
        "refresh_token": raw_refresh,
        "token_type": "bearer",
        "user": _user_dict(user),
        "default_workspace_id": ws.id,
    }


@router.post("/login")
def login(req: LoginRequest, db: Session = Depends(get_db)):
    email = req.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="This account has been deactivated.")

    access = create_access_token(user.id, user.email, user.role)
    raw_refresh, refresh_hash, refresh_exp = create_refresh_token(user.id)
    db.add(RefreshToken(user_id=user.id, token_hash=refresh_hash, expires_at=refresh_exp))
    log_audit(db, action="auth.login", resource_type="user", user_id=user.id, resource_id=user.id)
    db.commit()
    return {
        "access_token": access,
        "refresh_token": raw_refresh,
        "token_type": "bearer",
        "user": _user_dict(user),
    }


@router.post("/refresh")
def refresh(req: RefreshRequest, db: Session = Depends(get_db)):
    token_hash = hash_token(req.refresh_token)
    rt = db.query(RefreshToken).filter(RefreshToken.token_hash == token_hash).first()
    if not rt or rt.revoked:
        raise HTTPException(status_code=401, detail="Invalid or revoked refresh token.")
    now = datetime.now(timezone.utc)
    exp = rt.expires_at if rt.expires_at.tzinfo else rt.expires_at.replace(tzinfo=timezone.utc)
    if exp < now:
        raise HTTPException(status_code=401, detail="Refresh token has expired.")
    user = db.get(User, rt.user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not active.")

    # Rotate refresh token
    rt.revoked = True
    new_raw, new_hash, new_exp = create_refresh_token(user.id)
    db.add(RefreshToken(user_id=user.id, token_hash=new_hash, expires_at=new_exp))
    access = create_access_token(user.id, user.email, user.role)
    db.commit()
    return {
        "access_token": access,
        "refresh_token": new_raw,
        "token_type": "bearer",
        "user": _user_dict(user),
    }


@router.post("/logout")
def logout(
    req: RefreshRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    token_hash = hash_token(req.refresh_token)
    rt = (
        db.query(RefreshToken)
        .filter(RefreshToken.token_hash == token_hash, RefreshToken.user_id == user.id)
        .first()
    )
    if rt:
        rt.revoked = True
    log_audit(db, action="auth.logout", resource_type="user", user_id=user.id, resource_id=user.id)
    db.commit()
    return {"status": "ok"}


@router.get("/me")
def get_me(user: User = Depends(get_current_user)):
    return _user_dict(user)


@router.patch("/me")
def update_me(
    req: ProfileUpdateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if req.full_name is not None:
        user.full_name = req.full_name.strip()
    if req.preferred_language is not None:
        user.preferred_language = req.preferred_language.strip()
    log_audit(db, action="user.profile_update", resource_type="user", user_id=user.id, resource_id=user.id)
    db.commit()
    db.refresh(user)
    return _user_dict(user)
