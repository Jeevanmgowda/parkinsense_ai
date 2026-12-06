#!/usr/bin/env python3
"""Safely import the original ParkSense SQLite prototype database."""
from __future__ import annotations
import argparse, hashlib, json, shutil, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import select

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.parksense.core.config import project_root, ensure_data_dirs
from backend.parksense.db.session import make_engine, make_session_factory, initialize
from backend.parksense.db.models import (ParkingLot,ParkingZone,ParkingSlot,OccupancyEvent,
    AudioEvent,LegacyOccupancySample,LegacyImport)
from backend.parksense.main import create_app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path,help='Path to an original ParkSense SQLite database')
    p.add_argument('--yes',action='store_true',help='Proceed without the interactive confirmation')
    args=p.parse_args();src=args.source.expanduser().resolve()
    if not src.is_file():p.error(f'Source database does not exist: {src}')
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    dest=project_root()/'data'/'parksense_ai.db';ensure_data_dirs()
    if dest.exists():
        backup=dest.with_name(f'{dest.name}.before-legacy-import.{datetime.now().strftime("%Y%m%d-%H%M%S")}')
        # SQLite's backup API includes committed WAL state.
        source_con=sqlite3.connect(dest);backup_con=sqlite3.connect(backup)
        source_con.backup(backup_con);backup_con.close();source_con.close()
        print('Destination backup:',backup)
    # Seed the default lot/layout from the existing config before mapping legacy slot IDs.
    create_app(project_root())
    engine=make_engine(dest);initialize(engine);Factory=make_session_factory(engine)
    with sqlite3.connect(f'file:{src}?mode=ro',uri=True) as old:
        old.row_factory=sqlite3.Row
        tables={r['name'] for r in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        known={'occupancy_samples','slot_events','vacancy_announcements'}
        if not (tables & known):p.error('Source has none of the expected legacy tables.')
        samples=list(old.execute('SELECT * FROM occupancy_samples')) if 'occupancy_samples' in tables else []
        events=list(old.execute('SELECT * FROM slot_events')) if 'slot_events' in tables else []
        announcements=list(old.execute('SELECT * FROM vacancy_announcements')) if 'vacancy_announcements' in tables else []
    report={'source_sha256':digest,'samples_seen':len(samples),'events_seen':len(events),'announcements_seen':len(announcements),'samples_imported':0,'events_imported':0,'announcements_imported':0,'unmatched_slot_events':0}
    with Factory() as db:
        if db.scalar(select(LegacyImport).where(LegacyImport.source_hash==digest)):
            print('This exact source database has already been imported.');return 0
        lot=db.scalar(select(ParkingLot).order_by(ParkingLot.id))
        slot_map={s.name:s for s in db.scalars(select(ParkingSlot))}
        for row in samples:
            ts=datetime.fromtimestamp(float(row['timestamp']),timezone.utc)
            db.add(LegacyOccupancySample(source_hash=digest,legacy_id=str(row['id']),timestamp=ts,total=int(row['total']),free=int(row['free']),occupied=int(row['occupied']),unknown=int(row['unknown']),occupancy_pct=float(row['occupancy_pct']),source=str(row['source'])))
            report['samples_imported']+=1
        for row in events:
            slot=slot_map.get(str(row['slot_id']))
            if not slot or not lot:report['unmatched_slot_events']+=1;continue
            ts=datetime.fromtimestamp(float(row['timestamp']),timezone.utc)
            db.add(OccupancyEvent(lot_id=lot.id,slot_id=slot.id,old_state=str(row['old_state']),new_state=str(row['new_state']),data_origin='legacy_import',timestamp=ts))
            report['events_imported']+=1
        for row in announcements:
            ts=datetime.fromtimestamp(float(row['timestamp']),timezone.utc)
            db.add(AudioEvent(text=f"Legacy vacancy announcement recorded for slot {row['slot_id']}",status='legacy_imported',engine='legacy_record',wav_relpath=None,dedupe_key=f'legacy:{digest}:{row["id"]}',created_at=ts))
            report['announcements_imported']+=1
        db.add(LegacyImport(source_hash=digest,source_path=str(src),report_json=json.dumps(report)))
        if not args.yes:
            answer=input(f"Import {report['samples_seen']} samples, {report['events_seen']} transitions and {report['announcements_seen']} announcements? [y/N] ").strip().lower()
            if answer!='y':db.rollback();print('Cancelled; no legacy rows were imported. The verified destination backup is retained.');return 0
        db.commit()
    report_path=project_root()/'data'/'legacy-import-report.json';report_path.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2));print('Report:',report_path)
    return 0

if __name__=='__main__':raise SystemExit(main())
