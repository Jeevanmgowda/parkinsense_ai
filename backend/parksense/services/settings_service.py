from __future__ import annotations

import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.config import load_config
from ..db.models import Setting


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def seed_defaults(db: Session) -> dict[str, Any]:
    cfg = load_config()
    changed = False
    for key, value in cfg.items():
        if db.get(Setting, key) is None:
            db.add(Setting(key=key, value_json=json.dumps(value)))
            changed = True
    if changed:
        db.commit()
    return get(db)


def get(db: Session | None = None) -> dict[str, Any]:
    cfg = load_config()
    if db is None:
        return cfg
    for row in db.scalars(select(Setting)):
        try:
            val = json.loads(row.value_json) if row.value_json else {}
        except Exception:
            continue
        if isinstance(val, dict) and isinstance(cfg.get(row.key), dict):
            cfg[row.key] = _deep_merge(cfg[row.key], val)
        else:
            cfg[row.key] = val
    return cfg


def set_key(db: Session, key: str, value: Any) -> dict[str, Any]:
    row = db.get(Setting, key)
    if row is None:
        row = Setting(key=key, value_json=json.dumps(value))
        db.add(row)
    else:
        row.value_json = json.dumps(value)
    db.commit()
    return get(db)


def update_many(db: Session, updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        row = db.get(Setting, key)
        if row is None:
            db.add(Setting(key=key, value_json=json.dumps(value)))
        else:
            row.value_json = json.dumps(value)
    db.commit()
    return get(db)
