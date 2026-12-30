from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from .policy import Deal, FIELDS, Item, Snapshot, check, expected_snapshot, guard

SEED = (
    (1, "Альфа", "Открыта", 10, "Позвонить клиенту", "Обычный"),
    (2, "Бета", "Открыта", 2, "", "Обычный"),
    (3, "Гамма", "Открыта", 3, "Отправить предложение", "Обычный"),
    (4, "Дельта", "Закрыта", 20, "", "Обычный"),
    (5, "Эпсилон", "Открыта", 8, "", "Обычный"),
)
CREATE_DEALS = """
CREATE TABLE IF NOT EXISTS deals (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('Открыта', 'Закрыта')),
    days_without_contact INTEGER NOT NULL CHECK(days_without_contact >= 0),
    next_step TEXT NOT NULL,
    priority TEXT NOT NULL CHECK(priority IN ('Обычный', 'Высокий'))
)
"""
UPDATES = {
    "priority": "UPDATE deals SET priority = ? WHERE id = ? AND priority = ?",
    "next_step": "UPDATE deals SET next_step = ? WHERE id = ? AND next_step = ?",
}


class StalePlan(RuntimeError):
    pass


class CommitUncertain(RuntimeError):
    pass


class UnexpectedWrite(RuntimeError):
    pass


def connect(path: Path, mode: str = "ro", timeout: float = 2.0) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True, timeout=timeout)


def reset_demo(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path, "rwc")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(CREATE_DEALS)
        db.execute("DELETE FROM deals")
        db.executemany("INSERT INTO deals VALUES (?, ?, ?, ?, ?, ?)", SEED)


def _snapshot(db: sqlite3.Connection) -> Snapshot:
    rows = db.execute(f"SELECT {', '.join(FIELDS)} FROM deals ORDER BY id LIMIT 6").fetchall()
    return tuple(Deal(*row) for row in rows)


def list_deals(path: Path, timeout: float = 2.0) -> Snapshot:
    with closing(connect(path, timeout=timeout)) as db:
        return _snapshot(db)


def apply_approved_plan(path: Path, original: Snapshot, items: tuple[Item, ...]) -> None:
    with closing(connect(path, "rw")) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
            current = _snapshot(db)
            if current != original:
                raise StalePlan("Данные изменились. Выполните новый анализ и согласуйте новый план")
            guard(current, items)
            for item in items:
                for change in item.changes:
                    cursor = db.execute(UPDATES[change.field], (change.after, item.deal_id, change.before))
                    if cursor.rowcount != 1:
                        raise StalePlan("Исходное значение изменилось")
            if not check(_snapshot(db), expected_snapshot(original, items)):
                raise UnexpectedWrite("Запись затронула незапланированные значения. Транзакция отменена")
        except (sqlite3.Error, StalePlan, UnexpectedWrite, ValueError):
            db.rollback()
            raise

        try:
            db.commit()
        except (sqlite3.Error, KeyboardInterrupt):
            # Closing rolls back any still-open transaction. The caller rereads on a new connection.
            raise CommitUncertain("Сбой commit. Требуется повторное чтение") from None
