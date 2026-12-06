from app.database.database import Database


def test_samples_and_vacancy_events_persist(tmp_path):
    db_path = tmp_path / "data" / "test.db"
    db = Database(db_path)
    db.record_sample({"total": 5, "free": 2, "occupied": 3, "unknown": 0}, "demo")
    db.record_transition("A1", "OCCUPIED", "FREE")
    db.record_transition("A2", "FREE", "OCCUPIED")

    history = db.history()
    assert len(history) == 1
    assert history[0]["total"] == 5
    assert history[0]["free"] == 2
    assert history[0]["occupancy_pct"] == 60.0
    assert db.event_counts() == {"vacancy_announcements": 1, "slot_transitions": 2}
    assert db.integrity_check() == "ok"

    reopened = Database(db_path)
    assert len(reopened.history()) == 1
    assert reopened.event_counts()["vacancy_announcements"] == 1
