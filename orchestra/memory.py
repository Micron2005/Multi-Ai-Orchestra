"""Persistent memory: conversation history + long-term facts (SQLite)."""
from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

DB_PATH = Path(os.getenv("ORCHESTRA_DB", "orchestra.db"))


class Memory:
    def __init__(self, db_path: Path | str = DB_PATH):
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            ts REAL NOT NULL)""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact TEXT NOT NULL UNIQUE,
            ts REAL NOT NULL)""")
        self.conn.commit()

    # --- conversation history ---
    def add_message(self, role: str, content: str) -> None:
        self.conn.execute("INSERT INTO messages (role, content, ts) VALUES (?, ?, ?)",
                          (role, content, time.time()))
        self.conn.commit()

    def get_messages(self, limit: int = 200) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?",
            (limit,)).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    def clear_messages(self) -> None:
        self.conn.execute("DELETE FROM messages")
        self.conn.commit()

    # --- long-term facts ---
    def add_facts(self, facts: list[str]) -> None:
        for fact in facts:
            fact = fact.strip()
            if fact:
                self.conn.execute(
                    "INSERT OR IGNORE INTO facts (fact, ts) VALUES (?, ?)",
                    (fact, time.time()))
        self.conn.commit()

    def get_facts(self, limit: int = 100) -> list[str]:
        rows = self.conn.execute(
            "SELECT fact FROM facts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [r[0] for r in reversed(rows)]

    def delete_fact(self, fact_id_or_text: str) -> None:
        self.conn.execute("DELETE FROM facts WHERE fact = ?", (fact_id_or_text,))
        self.conn.commit()

    def clear_facts(self) -> None:
        self.conn.execute("DELETE FROM facts")
        self.conn.commit()
