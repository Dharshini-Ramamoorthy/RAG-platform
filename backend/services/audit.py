"""Audit log helper and lightweight notification helper."""

from typing import Any, Optional

from sqlalchemy.orm import Session

from models.entities import AuditLog, Notification


def log_audit(
    db: Session,
    action: str,
    resource_type: str,
    user_id: Optional[int] = None,
    workspace_id: Optional[int] = None,
    resource_id: Optional[Any] = None,
    details: Optional[dict] = None,
) -> None:
    db.add(
        AuditLog(
            user_id=user_id,
            workspace_id=workspace_id,
            action=action,
            resource_type=resource_type,
            resource_id=str(resource_id) if resource_id is not None else None,
            details_json=details,
        )
    )


def notify_user(
    db: Session,
    user_id: int,
    title: str,
    message: str,
    level: str = "info",
) -> None:
    db.add(
        Notification(
            user_id=user_id,
            title=title,
            message=message,
            level=level,
        )
    )
