"""SQLite chỉ chứa ca bệnh MÔ PHỎNG và nhật ký phản hồi vô danh."""
import sqlite3
from contextlib import contextmanager
from .config import DB_PATH, FEATURES

@contextmanager
def conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()

def init_db():
    with conn() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS synthetic_patients (
            id INTEGER PRIMARY KEY, age INTEGER NOT NULL, bmi REAL NOT NULL,
            fasting_glucose REAL NOT NULL, hba1c REAL NOT NULL,
            systolic_bp REAL NOT NULL, family_history INTEGER NOT NULL,
            activity_minutes INTEGER NOT NULL, simulated_label INTEGER NOT NULL,
            split TEXT NOT NULL CHECK(split IN ('train','val','test'))
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT NOT NULL UNIQUE,
            style TEXT NOT NULL, helpful INTEGER NOT NULL CHECK(helpful IN (0,1)),
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )""")

def insert_dataset(X, y, split):
    init_db()
    with conn() as db:
        db.execute("DELETE FROM synthetic_patients")
        db.executemany(
            "INSERT INTO synthetic_patients (id, " + ",".join(FEATURES) + ", simulated_label, split) "
            "VALUES (" + ",".join("?" for _ in range(10)) + ")",
            [(int(i+1), *[float(v) for v in X[i]], int(y[i]), str(split[i])) for i in range(len(y))]
        )

def db_summary():
    init_db()
    with conn() as db:
        groups = db.execute("SELECT split, COUNT(*) AS n FROM synthetic_patients GROUP BY split").fetchall()
        feedback_count = db.execute("SELECT COUNT(*) AS n FROM feedback").fetchone()["n"]
    return {"rows": sum(r["n"] for r in groups), "splits": {r["split"]:r["n"] for r in groups},
            "feedback_count": feedback_count, "data_kind":"synthetic"}

def get_demo_patient(patient_id=1):
    with conn() as db:
        result = db.execute("SELECT * FROM synthetic_patients WHERE id = ?", (int(patient_id),)).fetchone()
        return dict(result) if result else None

def save_feedback(trace_id, style, helpful):
    with conn() as db:
        db.execute("INSERT OR IGNORE INTO feedback (trace_id, style, helpful) VALUES (?, ?, ?)",
                   (trace_id, style, 1 if helpful else 0))
