from pathlib import Path
import argparse, os
from ..core.config import data_root, ensure_data_dirs
from ..db.session import make_engine, make_session_factory, initialize

def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args();ensure_data_dirs()
    engine=make_engine(data_root()/'parksense_ai.db');initialize(engine);factory=make_session_factory(engine)
    from .processor import run_worker
    run_worker(factory,once=a.once)
if __name__=='__main__':main()
