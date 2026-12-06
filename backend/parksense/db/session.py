from pathlib import Path
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from .models import Base

def make_engine(db_path: Path):
    db_path.parent.mkdir(parents=True,exist_ok=True)
    engine=create_engine(f'sqlite:///{db_path}',connect_args={'check_same_thread':False,'timeout':10},future=True)
    @event.listens_for(engine,'connect')
    def _pragma(dbapi_conn, _):
        cur=dbapi_conn.cursor(); cur.execute('PRAGMA journal_mode=WAL'); cur.execute('PRAGMA foreign_keys=ON'); cur.execute('PRAGMA busy_timeout=10000'); cur.close()
    return engine

def initialize(engine): Base.metadata.create_all(engine)

def make_session_factory(engine): return sessionmaker(bind=engine,autoflush=False,expire_on_commit=False,future=True)
