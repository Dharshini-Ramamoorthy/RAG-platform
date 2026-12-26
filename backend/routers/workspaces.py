"""Workspace management, membership RBAC, and invitations."""

import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.dependencies import get_current_user, get_workspace_role, require_workspace_role
from core.security import hash_token
from database.session import get_db
from models.entities import User, Workspace, WorkspaceInvitation, WorkspaceMember
from services.audit import log_audit, notify_user

router = APIRouter(prefix="/api/v1/workspaces", tags=["workspaces"])


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    description: Optional[str] = None


class WorkspaceUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=150)
    description: Optional[str] = None


class InviteRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    role: str = Field(default="viewer", pattern="^(owner|editor|viewer)$")


class MemberRoleUpdate(BaseModel):
    role: str = Field(pattern="^(owner|editor|viewer)$")


def _ws_dict(ws: Workspace, role: Optional[str], member_count: int = 0, kb_count: int = 0) -> dict:
    return {
        "id": ws.id,
        "name": ws.name,
        "description": ws.description,
        "owner_id": ws.owner_id,
        "role": role,
        "member_count": member_count,
        "kb_count": kb_count,
        "created_at": ws.created_at.isoformat() if ws.created_at else None,
        "updated_at": ws.updated_at.isoformat() if ws.updated_at else None,
    }


@router.get("")
def list_workspaces(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if user.role == "admin":
        workspaces = db.query(Workspace).order_by(Workspace.id.asc()).all()
    else:
        member_ws_ids = [
            m.workspace_id
            for m in db.query(WorkspaceMember).filter(WorkspaceMember.user_id == user.id).all()
        ]
        workspaces = (
            db.query(Workspace)
            .filter((Workspace.owner_id == user.id) | (Workspace.id.in_(member_ws_ids or [-1])))
            .order_by(Workspace.id.asc())
            .all()
        )
    out = []
    for ws in workspaces:
        role = get_workspace_role(db, ws.id, user)
        out.append(_ws_dict(ws, role, len(ws.members), len(ws.knowledge_bases)))
    return out


@router.post("", status_code=status.HTTP_201_CREATED)
def create_workspace(
    req: WorkspaceCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    ws = Workspace(name=req.name.strip(), description=req.description, owner_id=user.id)
    db.add(ws)
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role="owner"))
    log_audit(db, action="workspace.create", resource_type="workspace", user_id=user.id, workspace_id=ws.id, resource_id=ws.id)
    db.commit()
    db.refresh(ws)
    return _ws_dict(ws, "owner", 1, 0)


@router.get("/{workspace_id}")
def get_workspace(
    workspace_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    ws = require_workspace_role(db, workspace_id, user, min_role="viewer")
    role = get_workspace_role(db, workspace_id, user)
    members = []
    for m in ws.members:
        u = db.get(User, m.user_id)
        if u:
            members.append(
                {
                    "id": m.id,
                    "user_id": u.id,
                    "email": u.email,
                    "full_name": u.full_name,
                    "role": m.role,
                    "joined_at": m.joined_at.isoformat() if m.joined_at else None,
                }
            )
    invitations = [
        {
            "id": inv.id,
            "email": inv.email,
            "role": inv.role,
            "status": inv.status,
            "expires_at": inv.expires_at.isoformat() if inv.expires_at else None,
        }
        for inv in db.query(WorkspaceInvitation)
        .filter(WorkspaceInvitation.workspace_id == workspace_id, WorkspaceInvitation.status == "pending")
        .all()
    ]
    data = _ws_dict(ws, role, len(members), len(ws.knowledge_bases))
    data["members"] = members
    data["invitations"] = invitations
    return data


@router.patch("/{workspace_id}")
def update_workspace(
    workspace_id: int,
    req: WorkspaceUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    ws = require_workspace_role(db, workspace_id, user, min_role="owner")
    if req.name is not None:
        ws.name = req.name.strip()
    if req.description is not None:
        ws.description = req.description
    log_audit(db, action="workspace.update", resource_type="workspace", user_id=user.id, workspace_id=ws.id, resource_id=ws.id)
    db.commit()
    db.refresh(ws)
    return _ws_dict(ws, get_workspace_role(db, workspace_id, user), len(ws.members), len(ws.knowledge_bases))


@router.delete("/{workspace_id}")
def delete_workspace(
    workspace_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    ws = require_workspace_role(db, workspace_id, user, min_role="owner")
    log_audit(db, action="workspace.delete", resource_type="workspace", user_id=user.id, resource_id=ws.id, details={"name": ws.name})
    db.delete(ws)
    db.commit()
    return {"status": "deleted", "workspace_id": workspace_id}


@router.post("/{workspace_id}/invitations", status_code=status.HTTP_201_CREATED)
def invite_member(
    workspace_id: int,
    req: InviteRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    ws = require_workspace_role(db, workspace_id, user, min_role="owner")
    email = req.email.strip().lower()
    target_user = db.query(User).filter(User.email == email).first()

    # If the user already exists, add them directly and also record invitation
    if target_user:
        existing = (
            db.query(WorkspaceMember)
            .filter(WorkspaceMember.workspace_id == workspace_id, WorkspaceMember.user_id == target_user.id)
            .first()
        )
        if existing:
            existing.role = req.role
        else:
            db.add(WorkspaceMember(workspace_id=workspace_id, user_id=target_user.id, role=req.role))
        notify_user(
            db,
            user_id=target_user.id,
            title="Added to workspace",
            message=f"You were added to '{ws.name}' with role '{req.role}'.",
            level="info",
        )
        log_audit(db, action="workspace.member_add", resource_type="workspace_member", user_id=user.id, workspace_id=workspace_id, details={"email": email, "role": req.role})
        db.commit()
        return {"status": "added", "email": email, "role": req.role}

    raw_tok = secrets.token_urlsafe(32)
    inv = WorkspaceInvitation(
        workspace_id=workspace_id,
        email=email,
        role=req.role,
        token_hash=hash_token(raw_tok),
        invited_by_id=user.id,
        status="pending",
        expires_at=datetime.now(timezone.utc) + timedelta(days=7),
    )
    db.add(inv)
    log_audit(db, action="workspace.invite", resource_type="workspace_invitation", user_id=user.id, workspace_id=workspace_id, details={"email": email, "role": req.role})
    db.commit()
    return {"status": "invited", "email": email, "role": req.role, "invitation_id": inv.id}


@router.patch("/{workspace_id}/members/{member_user_id}")
def update_member_role(
    workspace_id: int,
    member_user_id: int,
    req: MemberRoleUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    ws = require_workspace_role(db, workspace_id, user, min_role="owner")
    member = (
        db.query(WorkspaceMember)
        .filter(WorkspaceMember.workspace_id == workspace_id, WorkspaceMember.user_id == member_user_id)
        .first()
    )
    if not member:
        raise HTTPException(status_code=404, detail="Workspace member not found.")
    if member_user_id == ws.owner_id and req.role != "owner":
        raise HTTPException(status_code=400, detail="Cannot downgrade the workspace owner.")
    member.role = req.role
    log_audit(db, action="workspace.member_role", resource_type="workspace_member", user_id=user.id, workspace_id=workspace_id, resource_id=member_user_id, details={"role": req.role})
    db.commit()
    return {"status": "updated", "user_id": member_user_id, "role": req.role}


@router.delete("/{workspace_id}/members/{member_user_id}")
def remove_member(
    workspace_id: int,
    member_user_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    ws = require_workspace_role(db, workspace_id, user, min_role="owner")
    if member_user_id == ws.owner_id:
        raise HTTPException(status_code=400, detail="Cannot remove the workspace owner.")
    member = (
        db.query(WorkspaceMember)
        .filter(WorkspaceMember.workspace_id == workspace_id, WorkspaceMember.user_id == member_user_id)
        .first()
    )
    if not member:
        raise HTTPException(status_code=404, detail="Workspace member not found.")
    db.delete(member)
    log_audit(db, action="workspace.member_remove", resource_type="workspace_member", user_id=user.id, workspace_id=workspace_id, resource_id=member_user_id)
    db.commit()
    return {"status": "removed", "user_id": member_user_id}
