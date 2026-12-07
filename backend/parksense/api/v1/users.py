from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...auth.security import hash_password
from ...db.models import User
from ...schemas import CreateUserRequest
from ..deps import ROLE_LEVEL, audit_event, get_db, require_csrf, require_role, user_payload

router = APIRouter(prefix="/api/v1/users", tags=["users"])


@router.get("")
def list_users(
    user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
    limit: int = Query(100, ge=1, le=500),
):
    return {"items": [user_payload(u) for u in db.scalars(select(User).order_by(User.username).limit(limit))]}


@router.post("")
def create_user(
    payload: CreateUserRequest,
    user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    username = payload.username.strip().lower()
    password = payload.password
    r = payload.role
    if r not in ROLE_LEVEL or len(password) < 10 or len(username) < 3:
        raise HTTPException(422, "Invalid username, password or role")
    if db.scalar(select(User).where(User.username == username)):
        raise HTTPException(409, "Username already exists")
    u = User(username=username, password_hash=hash_password(password), role=r)
    db.add(u)
    audit_event(db, user, "user.create", "user", {"username": username, "role": r})
    db.commit()
    db.refresh(u)
    return user_payload(u)
