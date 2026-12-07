from __future__ import annotations

import os
import secrets
import time

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from ...auth.security import create_session, hash_password, token_hash, verify_password
from ...db.models import Session as LoginSession, User, now_utc
from ...schemas import AuthCredentials
from ..deps import audit_event, auth_user, get_db, require_csrf, user_payload

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def _cookie_secure(request: Request) -> bool:
    return os.environ.get("PARKSENSE_HTTPS", "0") == "1" or request.headers.get("x-forwarded-proto") == "https"


def _check_login_rate(request: Request) -> str:
    failures: dict[str, list[float]] = request.app.state.login_failures
    key = request.client.host if request.client else "unknown"
    now = time.time()
    window = [t for t in failures.get(key, []) if now - t < 900]
    if len(window) >= 8:
        raise HTTPException(429, "Too many login attempts. Try again in 15 minutes.")
    failures[key] = window
    return key


def _sweep_expired_sessions(db: Session) -> None:
    db.execute(delete(LoginSession).where(LoginSession.expires_at < now_utc()))


@router.get("/setup-status")
def setup_status(db: Session = Depends(get_db)):
    return {"needs_admin": db.scalar(select(func.count(User.id))) == 0}


@router.post("/setup")
def setup(payload: AuthCredentials, request: Request, db: Session = Depends(get_db)):
    peer = request.client.host if request.client else None
    allowed = {"127.0.0.1", "::1", "localhost"}
    if os.environ.get("PARKSENSE_ENV", "").lower() != "production":
        allowed.add("testclient")
    if peer not in allowed:
        raise HTTPException(
            403,
            "Initial administrator setup is restricted to a loopback connection. Use scripts/create_admin.py for local console setup.",
        )
    if db.scalar(select(func.count(User.id))) > 0:
        raise HTTPException(409, "Administrator already exists")
    username = payload.username.strip().lower()
    password = payload.password
    if len(username) < 3 or len(username) > 80:
        raise HTTPException(422, "Username must be 3–80 characters")
    if len(password) < 10 or password.lower() == username:
        raise HTTPException(422, "Password must be at least 10 characters and must not equal username")
    _sweep_expired_sessions(db)
    user = User(username=username, password_hash=hash_password(password), role="admin")
    db.add(user)
    db.commit()
    db.refresh(user)
    raw, csrf, _sess = create_session(db, user)
    db.commit()
    audit_event(db, user, "admin.setup", "user", {"username": username})
    db.commit()
    response = JSONResponse({"user": user_payload(user), "csrf_token": csrf})
    response.set_cookie(
        "ps_session",
        raw,
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(request),
        max_age=12 * 3600,
        path="/",
    )
    return response


@router.post("/login")
def login(payload: AuthCredentials, request: Request, db: Session = Depends(get_db)):
    rate_key = _check_login_rate(request)
    username = payload.username.strip().lower()
    password = payload.password
    user = db.scalar(select(User).where(User.username == username))
    if not user or not user.active or not verify_password(user.password_hash, password):
        request.app.state.login_failures.setdefault(rate_key, []).append(time.time())
        raise HTTPException(401, "Invalid username or password")
    request.app.state.login_failures.pop(rate_key, None)
    _sweep_expired_sessions(db)
    raw, csrf, _sess = create_session(db, user)
    user.last_login = now_utc()
    audit_event(db, user, "auth.login", "session", {})
    db.commit()
    response = JSONResponse({"user": user_payload(user), "csrf_token": csrf})
    response.set_cookie(
        "ps_session",
        raw,
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(request),
        max_age=12 * 3600,
        path="/",
    )
    return response


@router.post("/csrf")
@router.get("/csrf")
def csrf(request: Request, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    sess = request.state.session
    value = secrets.token_urlsafe(32)
    sess.csrf_hash = token_hash(value)
    db.commit()
    return {"csrf_token": value}


@router.get("/me")
def me(user: User = Depends(auth_user)):
    return {"user": user_payload(user)}


@router.post("/logout")
def logout(
    request: Request,
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    sess = request.state.session
    db.delete(sess)
    audit_event(db, user, "auth.logout", "session", {})
    db.commit()
    r = JSONResponse({"logged_out": True})
    r.delete_cookie("ps_session", path="/")
    return r
