#!/usr/bin/env python3
import getpass, sys
from pathlib import Path
from sqlalchemy import select
from backend.parksense.core.config import project_root, ensure_data_dirs
from backend.parksense.db.models import User
from backend.parksense.db.session import make_engine, make_session_factory, initialize
from backend.parksense.auth.security import hash_password

def main():
    ensure_data_dirs();engine=make_engine(project_root()/'data'/'parksense_ai.db');initialize(engine);F=make_session_factory(engine)
    with F() as db:
        if db.scalar(select(User).limit(1)):print('An administrator already exists.');return 1
        username=input('Administrator username: ').strip().lower();password=getpass.getpass('Password (minimum 10 chars): ');confirm=getpass.getpass('Confirm password: ')
        if len(username)<3 or len(password)<10 or password.lower()==username or password!=confirm:print('Invalid username or password requirements.');return 2
        db.add(User(username=username,password_hash=hash_password(password),role='admin'));db.commit();print('Administrator created. Sign in through http://localhost:8000');return 0
if __name__=='__main__':raise SystemExit(main())
