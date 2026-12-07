#!/usr/bin/env python3
"""Copy a local ParkSense SQLite database into Supabase / PostgreSQL."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.parksense.core.paths import db_path
from backend.parksense.db.models import Base
from backend.parksense.db.session import make_engine, run_migrations


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate ParkSense SQLite data to PostgreSQL.")
    parser.add_argument("--sqlite", default=str(db_path()), help="Path to source SQLite database")
    parser.add_argument("--target", default=os.environ.get("DATABASE_URL", ""), help="Target PostgreSQL DATABASE_URL")
    args = parser.parse_args()

    if not args.target or args.target.startswith("sqlite"):
        raise SystemExit("Provide a PostgreSQL --target URL or set DATABASE_URL.")

    os.environ["DATABASE_URL"] = args.target
    src_engine = create_engine(f"sqlite:///{Path(args.sqlite).resolve()}", future=True)
    dst_engine = make_engine()
    run_migrations(dst_engine)

    with src_engine.connect() as src, dst_engine.begin() as dst:
        for table in Base.metadata.sorted_tables:
            rows = src.execute(table.select()).mappings().all()
            if not rows:
                continue
            dst.execute(table.insert(), [dict(r) for r in rows])
            if "id" in table.c and table.c.id.autoincrement:
                max_id = max(r["id"] for r in rows if r.get("id") is not None)
                seq_name = f"{table.name}_id_seq"
                dst.execute(text(f"SELECT setval(pg_get_serial_sequence('{table.name}', 'id'), :v, true)"), {"v": max_id})
            print(f"Copied {len(rows)} rows -> {table.name}")

    print("SQLite -> PostgreSQL migration complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
