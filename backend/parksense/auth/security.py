from __future__ import annotations
import hashlib, secrets
from datetime import datetime, timedelta, timezone
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..db.models import User, Session as LoginSession, AuditLog

_hasher=PasswordHasher()
def hash_password(password: str) -> str: return _hasher.hash(password)
def verify_password(encoded: str, password: str) -> bool:
    try: return _hasher.verify(encoded,password)
    except Exception: return False
def token_hash(token: str) -> str: return hashlib.sha256(token.encode()).hexdigest()
def create_session(db: Session, user: User):
    raw=secrets.token_urlsafe(32); csrf=secrets.token_urlsafe(32)
    row=LoginSession(token_hash=token_hash(raw),csrf_hash=token_hash(csrf),user_id=user.id,
      expires_at=datetime.now(timezone.utc)+timedelta(hours=12))
    db.add(row); db.flush()
    return raw,csrf,row

def current_session(db: Session, raw: str | None):
    if not raw: return None
    row=db.get(LoginSession,token_hash(raw))
    if not row: return None
    expires=row.expires_at
    if expires.tzinfo is None: expires=expires.replace(tzinfo=timezone.utc)
    if expires < datetime.now(timezone.utc):
        db.delete(row); db.commit(); return None
    user=db.get(User,row.user_id)
    if not user or not user.active: return None
    return user,row

def audit(db: Session, user: User|None, action: str, entity: str='', details: dict|None=None):
    import json
    db.add(AuditLog(actor_user_id=user.id if user else None,action=action,entity=entity,details_json=json.dumps(details or {})))
