from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from . import crm, policy
from .config import Config, ConfigError, load_live_credentials
from .llm import AdapterError, HttpLLM, MockLLM, TOOLS

TASK = (
    "Проверь сделки по заданным правилам. Найди открытые сделки, требующие внимания, "
    "и объясни причины. Подготовь изменения приоритета и следующего шага. Покажи, "
    "что именно изменится, и дождись моего подтверждения. После применения "
    "проверь сохранённые данные и подготовь отчёт."
)


class ProposalRejected(policy.InvalidPlan):
    def __init__(self, category: str, detail: str | None = None) -> None:
        self.category = category
        super().__init__(detail or "Предложение отклонено проверкой аргументов")


@dataclass(frozen=True)
class Plan:
    run_id: str
    plan_id: str
    version: int
    snapshot: policy.Snapshot
    items: tuple[policy.Item, ...]

    @property
    def confirmation(self) -> str:
        return f"confirm {self.plan_id} v{self.version}"


class Harness:
    def __init__(self, config: Config, source: str = "manual", llm=None) -> None:
        self.config = config
        self.llm = llm
        self.run_id = uuid.uuid4().hex
        self.source = source
        self.status = "SCHEDULED" if source == "scheduled" else "READY"
        self.model_calls = 0
        self.tool_calls = 0
        self.events: list[dict] = []
        self._plan: Plan | None = None

    @property
    def plan(self) -> Plan | None:
        return self._plan

    def _log(self, step: str, **details) -> None:
        self.events.append({
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "run_id": self.run_id, "source": self.source, "step": step,
            "status": self.status, "model_calls": self.model_calls,
            "tool_calls": self.tool_calls, **details,
        })

    def _transition(self, status: str, step: str, **details) -> None:
        self.status = status
        self._log(step, **details)

    def scheduled(self, target: datetime) -> None:
        self._log("schedule", at=target.isoformat(), timezone=target.tzname())

    def cancel(self) -> None:
        if self.status in ("READY", "SCHEDULED", "RUNNING", "WAIT_APPROVAL"):
            self._transition("CANCELLED", "cancel")

    def analyze(self) -> None:
        if self.status not in ("READY", "SCHEDULED"):
            return
        self._transition("RUNNING", "analysis")
        deadline = time.monotonic() + self.config.active_timeout_seconds
        snapshot = None
        seen_calls = set()
        active_tool = None
        try:
            if self.llm is None:
                self.llm = (
                    HttpLLM(self.config, load_live_credentials(self.config))
                    if self.config.live else MockLLM()
                )
            messages = [
                {"role": "system", "content": self.config.prompt_path.read_text(encoding="utf-8")},
                {"role": "user", "content": TASK},
            ]
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.model_calls >= self.config.max_model_calls:
                    reason = "Истёк срок анализа" if remaining <= 0 else "Лимит обращений к модели"
                    self._transition("LIMIT", "analysis", reason=reason)
                    return
                if self.tool_calls >= self.config.max_tool_calls:
                    self._transition("LIMIT", "analysis", reason="Лимит инструментальных вызовов")
                    return

                started = time.monotonic()
                self.model_calls += 1
                try:
                    response = self.llm.complete(
                        messages, TOOLS, min(self.config.timeout_seconds, remaining)
                    )
                except AdapterError as exc:
                    if not exc.attempted:
                        self.model_calls -= 1
                    if exc.offered_calls is not None:
                        self.tool_calls += exc.offered_calls
                    self._log("model_result", result="ERROR", reason=str(exc),
                              latency_ms=self._elapsed(started), usage=exc.usage, cost=exc.cost,
                              finish_reason=exc.finish_reason,
                              offered_calls=exc.offered_calls,
                              error_category=exc.error_category)
                    raise
                self.tool_calls += len(response.calls)
                self._log("model_result", result="OK", latency_ms=self._elapsed(started),
                          usage=response.usage, cost=response.cost,
                          finish_reason=response.finish_reason,
                          offered_calls=len(response.calls))
                if len(response.calls) != 1:
                    raise policy.InvalidPlan("От модели ожидался один инструментальный вызов")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._transition("LIMIT", "analysis", reason="Истёк срок анализа")
                    return

                call = response.calls[0]
                if call.name not in ("list_deals", "propose_changes"):
                    self._log("tool_result", tool="unknown", result="ERROR")
                    raise policy.InvalidPlan("Модель запросила неизвестный инструмент")
                active_tool = call.name
                self._log("tool_call", tool=active_tool, argument="{}")
                if call.call_id in seen_calls:
                    raise policy.InvalidPlan("Модель вернула повторный идентификатор вызова")
                seen_calls.add(call.call_id)
                if call.name == "list_deals":
                    if call.arguments != {}:
                        raise policy.InvalidPlan("list_deals принимает пустой объект")
                    snapshot = crm.list_deals(self.config.db_path, timeout=min(2, remaining))
                    policy.validate_snapshot(snapshot)
                    messages.extend([
                        call.message(),
                        {"role": "tool", "tool_call_id": call.call_id, "content":
                         json.dumps([asdict(deal) for deal in snapshot], ensure_ascii=False)},
                    ])
                    self._log("tool_result", tool=call.name, result="OK",
                              deal_ids=[deal.id for deal in snapshot])
                    active_tool = None
                    continue

                if snapshot is None:
                    raise ProposalRejected("missing_snapshot")
                if not isinstance(call.arguments, dict):
                    raise ProposalRejected("invalid_arguments_type")
                if call.arguments:
                    raise ProposalRejected("unexpected_arguments")
                items = policy.build_plan(snapshot)
                policy.guard(snapshot, items)
                self._log("tool_result", tool=call.name, result="OK", deal_ids=[item.deal_id for item in items],
                          changes={item.deal_id: [change.field for change in item.changes] for item in items})
                active_tool = None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._transition("LIMIT", "analysis", reason="Истёк срок анализа")
                    return
                if not any(item.changes for item in items):
                    self._verify(snapshot, snapshot, timeout=min(2, remaining), deadline=deadline, no_op=True)
                    return
                self._plan = Plan(self.run_id, uuid.uuid4().hex, 1, snapshot, items)
                self._transition("WAIT_APPROVAL", "plan", plan_id=self._plan.plan_id, version=self._plan.version)
                return
        except (AdapterError, ConfigError, policy.InvalidPlan) as exc:
            if active_tool is not None:
                self._log("tool_result", tool=active_tool, result="ERROR", reason=str(exc),
                          error_category=getattr(exc, "category", None))
            self._transition("ERROR", "analysis", reason=str(exc))
        except (OSError, sqlite3.Error, UnicodeError):
            self._transition("ERROR", "analysis", tool=active_tool,
                             reason="Недоступны SQLite или системный промпт")

    def decide(self, answer: str) -> None:
        plan = self._plan
        if self.status != "WAIT_APPROVAL" or plan is None:
            self._log("approval", result="DENIED", reason="Нет ожидающего подтверждения плана")
            return
        if plan.run_id != self.run_id or answer != plan.confirmation:
            self._transition("REJECTED", "approval", result="DENIED", reason="Отклонено, запись не выполнялась")
            return

        self._transition("APPROVED", "approval", plan_id=plan.plan_id, version=plan.version)
        expected = policy.expected_snapshot(plan.snapshot, plan.items)
        self._transition("APPLYING", "apply_approved_plan")
        try:
            crm.apply_approved_plan(self.config.db_path, plan.snapshot, plan.items)
        except crm.StalePlan as exc:
            self._transition("ERROR", "apply_approved_plan", result="STALE_PLAN", reason=str(exc))
            return
        except crm.UnexpectedWrite as exc:
            self._transition("ERROR", "apply_approved_plan", result="ROLLED_BACK", reason=str(exc))
            return
        except crm.CommitUncertain:
            self._log("apply_approved_plan", result="COMMIT_UNCERTAIN")
            self._verify(expected, plan.snapshot, uncertain=True)
            return
        except (OSError, sqlite3.Error, policy.InvalidPlan, KeyboardInterrupt):
            self._transition("ERROR", "apply_approved_plan", result="ERROR",
                             reason="Операция записи прервана до подтверждённого commit")
            return

        self._log("apply_approved_plan", result="COMMITTED")
        self._verify(expected, plan.snapshot)

    def _verify(self, expected: policy.Snapshot, original: policy.Snapshot, *,
                uncertain: bool = False, no_op: bool = False, timeout: float = 2,
                deadline: float | None = None) -> None:
        step = "verify_saved_plan" if not no_op else "verify_no_changes"
        self._log(step, result="READING")
        try:
            actual = crm.list_deals(self.config.db_path, timeout=timeout)
        except (sqlite3.Error, OSError, KeyboardInterrupt):
            self._transition("ERROR", step, result="ERROR" if no_op else "ERROR_UNKNOWN",
                             reason="Повторное чтение SQLite не завершилось")
            return
        if deadline is not None and time.monotonic() >= deadline:
            self._transition("LIMIT", step, reason="Истёк срок анализа")
            return
        if policy.check(actual, expected):
            summary = "Изменения не требуются" if no_op else "Все поля пяти сохранённых сделок проверены"
            changed_deals = [after.id for before, after in zip(original, actual) if before != after]
            self._transition("COMPLETED", step, result="PASS", summary=summary,
                             count=len(actual), changed_deals=changed_deals)
        elif uncertain and policy.check(actual, original):
            self._transition("ERROR", step, result="UNCHANGED", reason="Обнаружен исходный снимок")
        else:
            actual_by_id = {deal.id: deal for deal in actual}
            expected_by_id = {deal.id: deal for deal in expected}
            differences = {}
            for deal_id in sorted(actual_by_id.keys() | expected_by_id.keys()):
                row = actual_by_id.get(deal_id)
                wanted = expected_by_id.get(deal_id)
                if row is None or wanted is None:
                    differences[deal_id] = "Запись отсутствует" if row is None else "Лишняя запись"
                elif row != wanted:
                    differences[deal_id] = [field for field in policy.FIELDS
                                            if getattr(row, field) != getattr(wanted, field)]
            self._transition("ERROR", step, result="ERROR_UNKNOWN" if uncertain else "MISMATCH",
                             reason="Снимок SQLite отличается от ожидаемого", differences=differences)

    @staticmethod
    def _elapsed(started: float) -> int:
        return round((time.monotonic() - started) * 1000)
