from __future__ import annotations

from dataclasses import dataclass, replace

OPEN, CLOSED = "Открыта", "Закрыта"
NORMAL, HIGH = "Обычный", "Высокий"
FOLLOW_UP = "Связаться с клиентом"
FIELDS = ("id", "name", "status", "days_without_contact", "next_step", "priority")
DEMO_IDS = (1, 2, 3, 4, 5)
MAX_REASON_LENGTH = 200


class InvalidPlan(ValueError):
    pass


@dataclass(frozen=True)
class Deal:
    id: int
    name: str
    status: str
    days_without_contact: int
    next_step: str
    priority: str


@dataclass(frozen=True)
class Change:
    field: str
    before: str
    after: str


@dataclass(frozen=True)
class Item:
    deal_id: int
    reason: str
    changes: tuple[Change, ...]


Snapshot = tuple[Deal, ...]


def validate_snapshot(snapshot: Snapshot) -> None:
    if tuple(deal.id for deal in snapshot) != DEMO_IDS or any(
        not isinstance(deal.name, str)
        or deal.status not in (OPEN, CLOSED)
        or type(deal.days_without_contact) is not int
        or deal.days_without_contact < 0
        or not isinstance(deal.next_step, str)
        or deal.priority not in (NORMAL, HIGH)
        for deal in snapshot
    ):
        raise InvalidPlan("Некорректный снимок учебной CRM")


def build_plan(snapshot: Snapshot) -> tuple[Item, ...]:
    validate_snapshot(snapshot)
    items = []
    for deal in snapshot:
        eligible = deal.status == OPEN and (deal.days_without_contact >= 7 or deal.next_step == "")
        if not eligible:
            continue
        reasons = []
        if deal.days_without_contact >= 7:
            reasons.append(f"нет контакта {deal.days_without_contact} дней")
        if deal.next_step == "":
            reasons.append("не указан следующий шаг")
        changes = []
        if deal.priority != HIGH:
            changes.append(Change("priority", deal.priority, HIGH))
        if deal.next_step == "":
            changes.append(Change("next_step", "", FOLLOW_UP))
        items.append(Item(deal.id, "; ".join(reasons), tuple(changes)))
    return tuple(items)


def guard(snapshot: Snapshot, items: tuple[Item, ...]) -> None:
    validate_snapshot(snapshot)
    allowed: dict[int, dict[str, Change]] = {}
    for deal in snapshot:
        if deal.status != OPEN or (deal.days_without_contact < 7 and deal.next_step != ""):
            continue
        expected = allowed[deal.id] = {}
        if deal.priority != HIGH:
            expected["priority"] = Change("priority", deal.priority, HIGH)
        if deal.next_step == "":
            expected["next_step"] = Change("next_step", "", FOLLOW_UP)

    seen = set()
    for item in items:
        if type(item.deal_id) is not int or item.deal_id not in allowed or item.deal_id in seen:
            raise InvalidPlan("Запрещённая или повторная сделка")
        if (
            not isinstance(item.reason, str)
            or not 1 <= len(item.reason) <= MAX_REASON_LENGTH
            or not item.reason.strip()
            or any(not char.isprintable() for char in item.reason)
        ):
            raise InvalidPlan("Недопустимая причина в плане")
        seen.add(item.deal_id)
        changes = {}
        for change in item.changes:
            if (
                not isinstance(change.field, str)
                or change.field not in allowed[item.deal_id]
                or change.field in changes
                or not isinstance(change.before, str)
                or not isinstance(change.after, str)
            ):
                raise InvalidPlan("Запрещённое или повторное изменение")
            changes[change.field] = change
        if changes != allowed[item.deal_id]:
            raise InvalidPlan("Правки расходятся с правилами или исходными значениями")
    if seen != allowed.keys():
        raise InvalidPlan("В плане пропущены подходящие сделки")


def expected_snapshot(snapshot: Snapshot, items: tuple[Item, ...]) -> Snapshot:
    changes = {item.deal_id: {change.field: change.after for change in item.changes} for item in items}
    return tuple(replace(deal, **changes.get(deal.id, {})) for deal in snapshot)


def check(actual: Snapshot, expected: Snapshot) -> bool:
    return actual == expected
