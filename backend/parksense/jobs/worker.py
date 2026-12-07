from pathlib import Path
import argparse, os
from ..core.paths import db_path, ensure_data_dirs
from ..db.session import make_engine, make_session_factory, initialize

def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args();ensure_data_dirs()
    engine=make_engine(db_path());initialize(engine);factory=make_session_factory(engine)
    from .processor import run_worker
    run_worker(factory,once=a.once)
if __name__=='__main__':main()
