from __future__ import annotations

import argparse
import json
import sqlite3
import time
from dataclasses import asdict
from datetime import datetime

from . import crm, policy
from .config import ConfigError, DEFAULT_DB_PATH, load_config
from .harness import Harness


def local_target(value: str) -> datetime:
    try:
        target = datetime.strptime(value, "%Y-%m-%d %H:%M:%S").astimezone()
    except (ValueError, OverflowError, OSError):
        raise argparse.ArgumentTypeError("Введите локальную дату в формате YYYY-MM-DD HH:MM:SS") from None
    if target.strftime("%Y-%m-%d %H:%M:%S") != value:
        raise argparse.ArgumentTypeError("Введите существующее локальное время в формате YYYY-MM-DD HH:MM:SS")
    return target


def wait_until(target: datetime) -> None:
    while (remaining := target.timestamp() - time.time()) > 0:
        time.sleep(min(remaining, 1))


def print_events(harness: Harness, start: int = 0) -> None:
    for event in harness.events[start:]:
        print(json.dumps(event, ensure_ascii=False), flush=True)


def print_plan(harness: Harness) -> None:
    plan = harness.plan
    assert plan is not None
    names = {deal.id: deal.name for deal in plan.snapshot}
    print(f"План {plan.plan_id}, версия {plan.version}")
    print("ID / Сделка | Поле | Было → Станет | Причина")
    for item in plan.items:
        name = json.dumps(names[item.deal_id], ensure_ascii=False)
        if not item.changes:
            print(f"{item.deal_id} / {name} | Правки отсутствуют | {item.reason}")
        for change in item.changes:
            before = json.dumps(change.before, ensure_ascii=False)
            after = json.dumps(change.after, ensure_ascii=False)
            print(f"{item.deal_id} / {name} | {change.field} | {before} → {after} | {item.reason}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Учебный агент локальной CRM")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reset-demo", help="Восстановить пять учебных сделок")
    sub.add_parser("show", help="Показать текущие сделки")
    manual = sub.add_parser("run", help="Запустить анализ")
    scheduled = sub.add_parser("schedule", help="Запланировать один анализ")
    scheduled.add_argument("--at", required=True, type=local_target)
    for command in (manual, scheduled):
        command.add_argument("--mode", choices=("mock", "live"), default="mock")
        command.add_argument("--max-model-calls", type=int, default=10)
    args = parser.parse_args(argv)

    harness = None
    printed = 0
    try:
        config = load_config(live=getattr(args, "mode", "mock") == "live",
                             max_model_calls=getattr(args, "max_model_calls", 10))
        if config.db_path == DEFAULT_DB_PATH and config.db_path.resolve() != DEFAULT_DB_PATH:
            raise ConfigError("Путь учебной базы перенаправлен. Операция остановлена")
        if args.command == "reset-demo":
            print("Сброс заменит сделки в учебной базе data/crm.sqlite3 исходными пятью записями.")
            if input("Для подтверждения введите RESET: ").strip() != "RESET":
                print("Сброс отменён")
                return 0
            crm.reset_demo(config.db_path)
            print("Учебная база сброшена")
            return 0

        if not config.db_path.is_file():
            raise ConfigError("Учебная база отсутствует. Выполните reset-demo")
        if args.command == "show":
            snapshot = crm.list_deals(config.db_path)
            policy.validate_snapshot(snapshot)
            for deal in snapshot:
                print(json.dumps(asdict(deal), ensure_ascii=False))
            return 0

        is_scheduled = args.command == "schedule"
        if is_scheduled and args.at.timestamp() <= time.time():
            raise ConfigError("Дата запуска должна быть в будущем")
        harness = Harness(config, source="scheduled" if is_scheduled else "manual")
        if is_scheduled:
            print(f"Ожидает запуска {args.at.isoformat()} ({args.at.tzname()})", flush=True)
            harness.scheduled(args.at)
            print_events(harness)
            printed = len(harness.events)
            wait_until(args.at)

        harness.analyze()
        print_events(harness, printed)
        printed = len(harness.events)
        if harness.status == "WAIT_APPROVAL":
            print_plan(harness)
            try:
                answer = input(f"Введите {harness.plan.confirmation} или reject: ").strip()
            except EOFError:
                answer = ""
            harness.decide(answer)
            print_events(harness, printed)
        return 0 if harness.status in ("COMPLETED", "REJECTED") else 1
    except ConfigError as exc:
        print(f"Ошибка. {exc}")
        return 2
    except (sqlite3.Error, OSError, policy.InvalidPlan):
        print("Ошибка. Проверка или операция с локальной базой не завершилась")
        return 1
    except (KeyboardInterrupt, EOFError):
        if harness is not None:
            harness.cancel()
            print_events(harness, printed)
        print("Ввод или выполнение прервано")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
