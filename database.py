"""
database.py - SQLite Database Management
Student Feedback Sentiment Analysis System
"""

import sqlite3
from datetime import datetime

DB_PATH = "database.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the feedback_data table if it doesn't exist."""
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback_data (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            text      TEXT    NOT NULL,
            sentiment TEXT    NOT NULL,
            corrected INTEGER DEFAULT 0,
            timestamp TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def insert_feedback(text: str, sentiment: str, corrected: bool = False):
    """Insert a new feedback record."""
    conn = get_connection()
    conn.execute(
        "INSERT INTO feedback_data (text, sentiment, corrected, timestamp) VALUES (?, ?, ?, ?)",
        (text, sentiment, int(corrected), datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()


def update_sentiment(record_id: int, corrected_sentiment: str):
    """Update sentiment for a specific record (user correction)."""
    conn = get_connection()
    conn.execute(
        "UPDATE feedback_data SET sentiment = ?, corrected = 1 WHERE id = ?",
        (corrected_sentiment, record_id)
    )
    conn.commit()
    conn.close()


def get_all_feedback():
    """Return all feedback records as a list of dicts."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM feedback_data ORDER BY timestamp DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_feedback_count():
    """Return total number of feedback records."""
    conn = get_connection()
    count = conn.execute("SELECT COUNT(*) FROM feedback_data").fetchone()[0]
    conn.close()
    return count


def get_recent_count(since_last_train: int):
    """Return number of records added after a given id threshold."""
    conn = get_connection()
    count = conn.execute(
        "SELECT COUNT(*) FROM feedback_data WHERE id > ?", (since_last_train,)
    ).fetchone()[0]
    conn.close()
    return count
