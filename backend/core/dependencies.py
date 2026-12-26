"""FastAPI auth and workspace RBAC dependencies."""

from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from core.security import decode_jwt
from database.session import get_db
from models.entities import KnowledgeBase, User, Workspace, WorkspaceMember

bearer_scheme = HTTPBearer(auto_error=False)

ROLE_RANK = {"viewer": 1, "editor": 2, "owner": 3}


def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> Optional[User]:
    if not credentials or not credentials.credentials:
        return None
    try:
        payload = decode_jwt(credentials.credentials)
    except ValueError:
        return None
    if payload.get("type") != "access":
        return None
    sub = payload.get("sub")
    if not sub:
        return None
    user = db.get(User, int(sub))
    if not user or not user.is_active:
        return None
    return user


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = decode_jwt(credentials.credentials)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    if payload.get("type") != "access":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token required.",
        )
    user = db.get(User, int(payload["sub"]))
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or inactive.",
        )
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges required.",
        )
    return user


def get_workspace_role(db: Session, workspace_id: int, user: User) -> Optional[str]:
    if user.role == "admin":
        return "owner"
    ws = db.get(Workspace, workspace_id)
    if not ws:
        return None
    if ws.owner_id == user.id:
        return "owner"
    member = (
        db.query(WorkspaceMember)
        .filter(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == user.id,
        )
        .first()
    )
    return member.role if member else None


def require_workspace_role(
    db: Session, workspace_id: int, user: User, min_role: str = "viewer"
) -> Workspace:
    ws = db.get(Workspace, workspace_id)
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    role = get_workspace_role(db, workspace_id, user)
    if not role or ROLE_RANK.get(role, 0) < ROLE_RANK.get(min_role, 1):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Workspace '{min_role}' role required.",
        )
    return ws


def require_kb_access(
    db: Session, kb_id: int, user: User, min_role: str = "viewer", write: bool = False
) -> KnowledgeBase:
    kb = db.get(KnowledgeBase, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found.")
    if kb.is_builtin:
        if write or kb.is_read_only and min_role != "viewer":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="The built-in IndicQA knowledge base is read-only.",
            )
        return kb
    if kb.workspace_id is None:
        if user.role != "admin" and kb.created_by_id != user.id:
            raise HTTPException(status_code=403, detail="Access denied.")
        return kb
    require_workspace_role(db, kb.workspace_id, user, min_role=min_role)
    if write and kb.is_read_only:
        raise HTTPException(status_code=403, detail="Knowledge base is read-only.")
    return kb
