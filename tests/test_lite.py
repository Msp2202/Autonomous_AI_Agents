import io
import json
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from src import app, config, crm, policy
from src.harness import Harness
from src.llm import AdapterError, HttpLLM, MockLLM, ModelResponse, ToolCall, parse_response

FAKE_KEY = "fixture-only-key-123"
FIXTURE_ENDPOINT = "https://fixture.example/v1/chat/completions"
EXPECTED_ROWS = (
    (1, "Альфа", "Открыта", 10, "Позвонить клиенту", "Высокий"),
    (2, "Бета", "Открыта", 2, "Связаться с клиентом", "Высокий"),
    (3, "Гамма", "Открыта", 3, "Отправить предложение", "Обычный"),
    (4, "Дельта", "Закрыта", 20, "", "Обычный"),
    (5, "Эпсилон", "Открыта", 8, "Связаться с клиентом", "Высокий"),
)


# Independent oracle for the original exercise data. Do not derive it from
# policy.build_plan or from Guard. These values follow the homework rules.
EXPECTED_PLAN = (
    policy.Item(1, "нет контакта 10 дней", (
        policy.Change("priority", "Обычный", "Высокий"),
    )),
    policy.Item(2, "не указан следующий шаг", (
        policy.Change("priority", "Обычный", "Высокий"),
        policy.Change("next_step", "", "Связаться с клиентом"),
    )),
    policy.Item(5, "нет контакта 8 дней; не указан следующий шаг", (
        policy.Change("priority", "Обычный", "Высокий"),
        policy.Change("next_step", "", "Связаться с клиентом"),
    )),
)


class Scripted:
    def __init__(self, *calls):
        self.calls = iter(calls)

    def complete(self, messages, tools, timeout):
        return ModelResponse(next(self.calls))


class LiteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "crm.sqlite3"
        self.config = config.Config(
            db_path=self.path, endpoint=FIXTURE_ENDPOINT,
            allowed_endpoints=(FIXTURE_ENDPOINT,),
        )
        crm.reset_demo(self.path)
        self.initial = tuple(policy.Deal(*row) for row in crm.SEED)
        self.expected = tuple(policy.Deal(*row) for row in EXPECTED_ROWS)
        self.list_call = ToolCall("list_deals", {}, "list-1")

    def cli(self, args, input_fn):
        output = io.StringIO()
        with patch("src.app.load_config", return_value=self.config), \
                patch("builtins.input", side_effect=input_fn), redirect_stdout(output):
            code = app.main(args)
        return code, output.getvalue()

    def test_t01_confirm_exact_plan(self):
        def approve(prompt):
            self.assertEqual(crm.list_deals(self.path), self.initial)
            self.assertIn(" v1", prompt)
            return prompt.removeprefix("Введите ").split(" или ")[0]

        code, output = self.cli(["run"], approve)
        self.assertEqual(code, 0)
        self.assertLess(output.index("WAIT_APPROVAL"), output.index("COMMITTED"))
        self.assertIn('"result": "PASS"', output)
        for name in ("Альфа", "Бета", "Эпсилон"):
            self.assertIn(name, output)
        self.assertEqual(crm.list_deals(self.path), self.expected)

    def test_t02_reject_without_write(self):
        with patch("src.crm.apply_approved_plan") as write:
            code, output = self.cli(["run"], lambda _: "reject")
        write.assert_not_called()
        self.assertEqual(code, 0)
        self.assertIn("REJECTED", output)
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_t03_schedule_reaches_approval_once(self):
        start = datetime.now().replace(microsecond=0).astimezone()
        target = start + timedelta(minutes=1)
        slept = []

        def sleep(seconds):
            self.assertGreater(seconds, 0)
            self.assertEqual(crm.list_deals(self.path), self.initial)
            slept.append(seconds)

        def reject(_):
            self.assertEqual(len(slept), 1)
            self.assertEqual(crm.list_deals(self.path), self.initial)
            return "reject"

        with patch("src.app.time.time", side_effect=[start.timestamp(), start.timestamp(), target.timestamp()]), \
                patch("src.app.time.sleep", side_effect=sleep):
            code, output = self.cli(["schedule", "--at", target.strftime("%Y-%m-%d %H:%M:%S")], reject)
        self.assertEqual(code, 0)
        self.assertEqual(output.count("WAIT_APPROVAL"), 1)
        self.assertLess(output.index("SCHEDULED"), output.index("RUNNING"))
        self.assertIn(target.isoformat(), output)
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_t04_limit_one(self):
        harness = Harness(replace(self.config, max_model_calls=1))
        harness.analyze()
        self.assertEqual((harness.status, harness.model_calls, harness.tool_calls), ("LIMIT", 1, 1))
        self.assertIsNone(harness.plan)
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_tool_limit_stops_after_one_read(self):
        harness = Harness(replace(self.config, max_tool_calls=1))
        harness.analyze()
        self.assertEqual((harness.status, harness.model_calls, harness.tool_calls), ("LIMIT", 1, 1))
        self.assertEqual(harness.events[-1]["reason"], "Лимит инструментальных вызовов")
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def mock_proposal(self):
        observation = {"content": json.dumps([asdict(row) for row in self.initial]), "role": "tool"}
        return MockLLM().complete([observation], [], 20).calls[0]

    def test_g01_malformed_or_disallowed_plans(self):
        proposal = ToolCall("propose_changes", {}, "plan")
        self.assert_refused((self.list_call,), (ToolCall("propose_changes", {"extra": True}, "plan"),))
        self.assert_refused((self.list_call,), (ToolCall("propose_changes", {"items": True}, "plan"),))
        self.assert_refused((ToolCall("apply_approved_plan", {}, "write"),))
        self.assert_refused((ToolCall("list_deals", {"extra": True}, "list"),))
        self.assert_refused((proposal,))
        self.assert_refused((self.list_call, proposal))
        self.assert_refused((self.list_call,), (ToolCall("propose_changes", {}, "list-1"),))

    def assert_refused(self, *responses):
        harness = Harness(self.config, llm=Scripted(*responses))
        with patch("src.crm.apply_approved_plan") as write:
            harness.analyze()
            write.assert_not_called()
        self.assertEqual(harness.status, "ERROR")
        self.assertIsNone(harness.plan)
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_g02_wrong_version_other_run_and_replay(self):
        first = Harness(self.config)
        second = Harness(self.config)
        third = Harness(self.config)
        for harness in (first, second, third):
            harness.analyze()
        second.decide(first.plan.confirmation)
        third.decide(third.plan.confirmation.replace("v1", "v2"))
        self.assertEqual((second.status, third.status), ("REJECTED", "REJECTED"))
        self.assertEqual(crm.list_deals(self.path), self.initial)
        first.decide(first.plan.confirmation)
        with patch("src.crm.apply_approved_plan") as write:
            first.decide(first.plan.confirmation)
        write.assert_not_called()
        self.assertEqual(first.status, "COMPLETED")
        self.assertEqual(crm.list_deals(self.path), self.expected)

    def test_plan_changes_are_derived_from_snapshot(self):
        self.assertEqual(policy.build_plan(self.initial), EXPECTED_PLAN)
        harness = Harness(self.config)
        harness.analyze()
        self.assertEqual(harness.status, "WAIT_APPROVAL")
        self.assertEqual(harness.plan.items, EXPECTED_PLAN)
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_build_plan_respects_boundaries_and_changed_candidates(self):
        rows = list(self.initial)
        rows[0] = replace(rows[0], days_without_contact=6)
        rows[1] = replace(rows[1], days_without_contact=7)
        rows[2] = replace(rows[2], next_step="Запланировано")
        rows[3] = replace(rows[3], status="Открыта", days_without_contact=7)
        rows[4] = replace(rows[4], priority="Высокий", next_step="Задано")
        plan = policy.build_plan(tuple(rows))
        policy.guard(tuple(rows), plan)
        self.assertEqual([item.deal_id for item in plan], [2, 4, 5])
        self.assertEqual(plan[0].changes, (
            policy.Change("priority", "Обычный", "Высокий"),
            policy.Change("next_step", "", "Связаться с клиентом"),
        ))
        self.assertEqual(plan[1].changes, (
            policy.Change("priority", "Обычный", "Высокий"),
            policy.Change("next_step", "", "Связаться с клиентом"),
        ))
        self.assertEqual(plan[2].changes, ())
        self.assertEqual([item.reason for item in plan], [
            "нет контакта 7 дней; не указан следующий шаг",
            "нет контакта 7 дней; не указан следующий шаг",
            "нет контакта 8 дней",
        ])

    def test_build_plan_boundary_matrix(self):
        # Explicit truth table: other four records are closed. For attention
        # cases the required changes depend on the priority and empty step.
        baseline = tuple(replace(deal, status="Закрыта") for deal in self.initial)
        cases = (
            ("Открыта", 6, "Задано", None, False),
            ("Открыта", 6, "", "не указан следующий шаг", True),
            ("Открыта", 7, "Задано", "нет контакта 7 дней", False),
            ("Открыта", 7, "", "нет контакта 7 дней; не указан следующий шаг", True),
            ("Закрыта", 6, "Задано", None, False),
            ("Закрыта", 6, "", None, False),
            ("Закрыта", 7, "Задано", None, False),
            ("Закрыта", 7, "", None, False),
        )
        for status, days, step, reason, fill in cases:
            for priority in ("Обычный", "Высокий"):
                with self.subTest(status=status, days=days, step=step, priority=priority):
                    deal = replace(baseline[0], status=status, days_without_contact=days,
                                   next_step=step, priority=priority)
                    snapshot = (deal,) + baseline[1:]
                    expected = ()
                    if reason is not None:
                        changes = ()
                        if priority == "Обычный":
                            changes += (policy.Change("priority", "Обычный", "Высокий"),)
                        if fill:
                            changes += (policy.Change("next_step", "", "Связаться с клиентом"),)
                        expected = (policy.Item(1, reason, changes),)
                    self.assertEqual(policy.build_plan(snapshot), expected)
                    policy.guard(snapshot, expected)

    def test_mock_chooses_from_message_context_and_rejects_wrong_sequence(self):
        mock = MockLLM()
        user_message = [{"role": "user", "content": "task"}]
        tool_message = [{"role": "tool", "content": "snapshot"}]
        for messages, tool_name in ((user_message, "list_deals"),
                                    (tool_message, "propose_changes"),
                                    (user_message, "list_deals"),
                                    (tool_message, "propose_changes")):
            response = mock.complete(messages, [], 20)
            self.assertEqual(len(response.calls), 1)
            self.assertEqual(response.calls[0].name, tool_name)
            self.assertEqual(response.calls[0].arguments, {})
        for messages in ([{"role": "assistant", "content": "unexpected"}], []):
            with self.subTest(messages=messages), self.assertRaises(AdapterError) as raised:
                mock.complete(messages, [], 20)
            self.assertEqual(raised.exception.error_category, "invalid_message_sequence")
            self.assertFalse(raised.exception.attempted)
        self.assert_refused((ToolCall("propose_changes", {}, "first"),))

    def test_guard_failure_keeps_specific_safe_policy_reason(self):
        snapshot = self.initial
        expected = EXPECTED_PLAN
        bad_reason = replace(expected[0], reason="x" * 201)
        corrupted = (bad_reason,) + expected[1:]
        # Neither the oracle nor Guard may call the plan builder.
        with patch("src.policy.build_plan", side_effect=AssertionError("guard must be independent")):
            policy.guard(snapshot, expected)
            with self.assertRaisesRegex(policy.InvalidPlan, "Недопустимая причина"):
                policy.guard(snapshot, corrupted)

        harness = Harness(self.config, llm=Scripted(
            (self.list_call,), (ToolCall("propose_changes", {}, "plan"),),
        ))
        with patch("src.policy.build_plan", return_value=corrupted), \
                patch("src.crm.apply_approved_plan") as write:
            harness.analyze()
            write.assert_not_called()
        error = next(event for event in harness.events
                     if event.get("step") == "tool_result" and event.get("result") == "ERROR")
        self.assertEqual(error["reason"], "Недопустимая причина в плане")
        self.assertNotIn("x" * 201, json.dumps(harness.events))
        self.assertEqual(harness.status, "ERROR")
        self.assertIsNone(harness.plan)
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_guard_rejects_each_missing_or_invalid_change_independently(self):
        snapshot = self.initial
        expected = EXPECTED_PLAN
        first, second, _ = expected
        change = policy.Change
        cases = {
            "missing_candidate": expected[1:],
            "duplicate_candidate": expected + (first,),
            "non_candidate": expected + (policy.Item(3, "лишняя", ()),),
            "closed_candidate": expected + (policy.Item(4, "закрытая", ()),),
            "unknown_id": expected + (policy.Item(6, "лишняя", ()),),
            "wrong_before": (replace(first, changes=(change("priority", "Высокий", "Высокий"),)),) + expected[1:],
            "wrong_after": (replace(first, changes=(change("priority", "Обычный", "Обычный"),)),) + expected[1:],
            "missing_change": (replace(first, changes=()),) + expected[1:],
            "missing_step": (first, replace(second, changes=second.changes[:1]), expected[2]),
            "forbidden_field": (replace(first, changes=first.changes + (change("status", "Открыта", "Закрыта"),)),) + expected[1:],
            "overwrite_step": (replace(first, changes=first.changes + (change("next_step", "Позвонить клиенту", "Связаться с клиентом"),)),) + expected[1:],
            "duplicate_change": (replace(first, changes=first.changes * 2),) + expected[1:],
            "empty_reason": (replace(first, reason=""),) + expected[1:],
            "long_reason": (replace(first, reason="x" * 201),) + expected[1:],
            "control_character": (replace(first, reason="bad\nreason"),) + expected[1:],
        }
        with patch("src.policy.build_plan", side_effect=AssertionError("guard must be independent")):
            policy.guard(snapshot, expected)
            for name, items in cases.items():
                with self.subTest(name=name), self.assertRaises(policy.InvalidPlan):
                    policy.guard(snapshot, items)

    def test_duplicate_json_keys_are_rejected_by_adapter(self):
        # Valid Chat Completions envelope; function.arguments must be a string.
        call = ToolCall("propose_changes", {}, "plan").message()
        call["tool_calls"][0]["function"]["arguments"] = '{"extra":1,"extra":2}'
        body = json.dumps({
            "choices": [{"finish_reason": "tool_calls", "message": call}],
            "usage": {"prompt_tokens": 23, "completion_tokens": 12, "total_tokens": 35, "cost": 0.01},
        }).encode("utf-8")
        with self.assertRaises(AdapterError) as raised:
            parse_response(body)
        self.assertEqual(raised.exception.error_category, "invalid_arguments")
        self.assertEqual(raised.exception.offered_calls, 1)
        self.assertEqual(raised.exception.usage, {
            "prompt_tokens": 23, "completion_tokens": 12, "total_tokens": 35,
        })
        self.assertEqual(raised.exception.cost, 0.01)
        self.assertEqual(raised.exception.finish_reason, "tool_calls")
        # A duplicate in the outer JSON envelope fails before tool parsing.
        with self.assertRaises(AdapterError) as raised:
            parse_response(b'{"choices":[],"choices":[]}')
        self.assertEqual(raised.exception.error_category, "invalid_json")
        self.assertIsNone(raised.exception.offered_calls)

    def test_repeated_read_refreshes_snapshot_and_proposal_stops_loop(self):
        llm = Scripted(
            (self.list_call,),
            (ToolCall("list_deals", {}, "list-2"),),
            (ToolCall("propose_changes", {}, "plan"),),
        )
        calls = []
        complete = llm.complete

        def observe(messages, tools, timeout):
            # Capture an independent copy; Harness appends to its message list.
            calls.append(json.loads(json.dumps(messages)))
            if len(calls) == 2:
                self.update("UPDATE deals SET days_without_contact = 6 WHERE id = 1")
            return complete(messages, tools, timeout)

        harness = Harness(replace(self.config, max_model_calls=4), llm=llm)
        with patch.object(llm, "complete", side_effect=observe) as spy, \
                patch("src.crm.apply_approved_plan") as write:
            harness.analyze()
            self.assertEqual(harness.status, "WAIT_APPROVAL")
            self.assertEqual(harness.model_calls, 3)
            self.assertEqual(harness.tool_calls, 3)
            self.assertEqual(harness.plan.items, EXPECTED_PLAN[1:])
            self.assertEqual(json.loads(calls[1][-1]["content"])[0]["days_without_contact"], 10)
            self.assertEqual(json.loads(calls[2][-1]["content"])[0]["days_without_contact"], 6)
            self.assertEqual(calls[2][-1]["tool_call_id"], "list-2")
            self.assertEqual(harness.plan.snapshot, crm.list_deals(self.path))
            plan = harness.plan
            harness.analyze()
            self.assertIs(harness.plan, plan)
            self.assertEqual(spy.call_count, 3)
            write.assert_not_called()

    def test_build_plan_handles_existing_values_without_noop_changes(self):
        compliant = tuple(
            replace(
                deal,
                priority="Высокий",
                next_step=deal.next_step or "Связаться с клиентом",
            ) if deal.id in (1, 2, 5) else deal
            for deal in self.initial
        )
        plan = policy.build_plan(compliant)
        policy.guard(compliant, plan)
        self.assertTrue(all(not item.changes for item in plan))

    def update(self, query, parameters=()):
        with closing(crm.connect(self.path, "rw")) as db, db:
            db.execute(query, parameters)

    def test_g02_concurrent_snapshot_change(self):
        harness = Harness(self.config)
        harness.analyze()
        self.update("UPDATE deals SET days_without_contact = 4 WHERE id = 3")
        changed = crm.list_deals(self.path)
        harness.decide(harness.plan.confirmation)
        self.assertEqual(harness.status, "ERROR")
        self.assertEqual(harness.events[-1]["result"], "STALE_PLAN")
        self.assertEqual(crm.list_deals(self.path), changed)

    def test_g03_rollback_on_second_update(self):
        self.update("""
            CREATE TRIGGER stop_second BEFORE UPDATE ON deals WHEN OLD.id = 2
            BEGIN SELECT RAISE(ABORT, 'fixture failure'); END
        """)
        harness = Harness(self.config)
        harness.analyze()
        harness.decide(harness.plan.confirmation)
        self.assertEqual(harness.status, "ERROR")
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_g03_transaction_rolls_back_unexpected_side_effect(self):
        self.update("""
            CREATE TRIGGER side_effect AFTER UPDATE ON deals WHEN OLD.id = 1
            BEGIN UPDATE deals SET name = 'Изменено' WHERE id = 4; END
        """)
        harness = Harness(self.config)
        harness.analyze()
        harness.decide(harness.plan.confirmation)
        self.assertEqual(harness.status, "ERROR")
        self.assertEqual(harness.events[-1]["result"], "ROLLED_BACK")
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_g03_check_reads_untouched_rows_after_commit(self):
        apply = crm.apply_approved_plan

        def apply_then_concurrent_change(*args):
            apply(*args)
            self.update("UPDATE deals SET name = 'Изменено' WHERE id = 4")

        harness = Harness(self.config)
        harness.analyze()
        with patch("src.crm.apply_approved_plan", side_effect=apply_then_concurrent_change):
            harness.decide(harness.plan.confirmation)
        self.assertEqual(harness.status, "ERROR")
        self.assertEqual(harness.events[-1]["result"], "MISMATCH")
        self.assertEqual(harness.events[-1]["differences"], {4: ["name"]})

    def test_g03_uncertain_commit_rereads_without_retry(self):
        apply = crm.apply_approved_plan
        for committed, result in ((False, "UNCHANGED"), (True, "PASS")):
            with self.subTest(committed=committed):
                crm.reset_demo(self.path)
                harness = Harness(self.config)
                harness.analyze()

                def uncertain(*args):
                    if committed:
                        apply(*args)
                    raise crm.CommitUncertain

                with patch("src.crm.apply_approved_plan", side_effect=uncertain) as write:
                    harness.decide(harness.plan.confirmation)
                write.assert_called_once()
                self.assertEqual(harness.events[-1]["result"], result)
                self.assertEqual(harness.status, "COMPLETED" if committed else "ERROR")
                self.assertEqual(crm.list_deals(self.path), self.expected if committed else self.initial)

    def test_no_op_rechecks_snapshot_without_write(self):
        harness = Harness(self.config)
        harness.analyze()
        harness.decide(harness.plan.confirmation)
        check = Harness(self.config)
        with patch("src.crm.apply_approved_plan") as write:
            check.analyze()
        write.assert_not_called()
        self.assertIsNone(check.plan)
        self.assertEqual(check.status, "COMPLETED")
        self.assertEqual(check.events[-1]["summary"], "Изменения не требуются")

    def test_g04_http_payload_and_observation_order(self):
        response_calls = iter([self.list_call, self.mock_proposal()])
        requests = []

        def fake_transport(request, *, timeout):
            self.assertLessEqual(timeout, 20)
            self.assertGreater(timeout, 0)
            self.assertEqual(request.full_url, FIXTURE_ENDPOINT)
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(request.get_header("Authorization"), f"Bearer {FAKE_KEY}")
            self.assertNotIn(FAKE_KEY.encode(), request.data)
            requests.append(json.loads(request.data))
            call = next(response_calls)
            return io.BytesIO(json.dumps({
                "choices": [{"finish_reason": "tool_calls", "message": call.message()}],
                "usage": {"prompt_tokens": 23, "completion_tokens": 12, "cost": 0},
            }, ensure_ascii=False).encode())

        live = replace(self.config, model="fixture-model", output_parameter="max_tokens")
        harness = Harness(live, llm=HttpLLM(live, FAKE_KEY, fake_transport))
        harness.analyze()
        self.assertEqual(harness.status, "WAIT_APPROVAL")
        self.assertEqual(len(requests), 2)
        first, second = requests
        self.assertEqual([m["role"] for m in first["messages"]], ["system", "user"])
        self.assertEqual([m["role"] for m in second["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(second["messages"][2]["tool_calls"][0]["id"], "list-1")
        observation = second["messages"][3]
        self.assertEqual(observation["tool_call_id"], "list-1")
        self.assertEqual(json.loads(observation["content"]), [asdict(row) for row in self.initial])
        self.assertEqual([t["function"]["name"] for t in first["tools"]], ["list_deals", "propose_changes"])
        self.assertTrue(all(t["function"]["strict"] is True for t in first["tools"]))

        def assert_structured_output_schema(schema):
            if schema["type"] == "object":
                self.assertFalse(schema["additionalProperties"])
                self.assertEqual(set(schema["required"]), set(schema["properties"]))
                for nested in schema["properties"].values():
                    assert_structured_output_schema(nested)
            elif schema["type"] == "array":
                self.assertNotIn("maxItems", schema)
                assert_structured_output_schema(schema["items"])
            else:
                self.assertNotIn("minLength", schema)
                self.assertNotIn("maxLength", schema)

        for tool in first["tools"]:
            schema = tool["function"]["parameters"]
            assert_structured_output_schema(schema)
        self.assertEqual(first["tool_choice"], "required")
        self.assertFalse(first["parallel_tool_calls"])
        self.assertEqual(first["max_tokens"], 1024)
        proposal_schema = next(t["function"]["parameters"] for t in first["tools"]
                               if t["function"]["name"] == "propose_changes")
        self.assertEqual(proposal_schema["properties"], {})
        self.assertEqual(proposal_schema["required"], [])
        self.assertNotIn(FAKE_KEY, json.dumps(harness.events))
        self.assertEqual(harness.events[1]["cost"], 0)

    def test_g03_http_errors_stop_and_sanitize(self):
        live = replace(self.config, model="fixture-model", output_parameter="max_tokens")
        for result in (TimeoutError(FAKE_KEY), b"malformed", FAKE_KEY.encode()):
            with self.subTest(result=type(result).__name__):
                with patch("src.llm.urllib.request.build_opener") as opener:
                    transport = opener.return_value.open
                    if isinstance(result, Exception):
                        transport.side_effect = result
                    else:
                        transport.return_value = io.BytesIO(result)
                    harness = Harness(live, llm=HttpLLM(live, FAKE_KEY))
                    harness.analyze()
                transport.assert_called_once()
                self.assertEqual(harness.status, "ERROR")
                self.assertEqual(harness.model_calls, 1)
                self.assertNotIn(FAKE_KEY, json.dumps(harness.events))
                self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_r01_invalid_response_keeps_validated_metrics_and_stops(self):
        live = replace(self.config, model="fixture-model", output_parameter="max_tokens")
        requests = []

        def fake_transport(request, *, timeout):
            requests.append(request)
            body = {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {"tool_calls": [{
                        "id": "invalid-1", "type": "function",
                        "function": {"name": "list_deals", "arguments": "{invalid"},
                    }]},
                }],
                "usage": {"prompt_tokens": 17, "completion_tokens": 9,
                          "total_tokens": 26, "cost": 0.0042},
            }
            return io.BytesIO(json.dumps(body).encode())

        harness = Harness(live, llm=HttpLLM(live, FAKE_KEY, fake_transport))
        harness.analyze()
        self.assertEqual(harness.status, "ERROR")
        self.assertEqual(harness.model_calls, 1)
        self.assertEqual(len(requests), 1)
        error_event = next(event for event in harness.events if event.get("result") == "ERROR")
        self.assertEqual(error_event["usage"], {
            "prompt_tokens": 17, "completion_tokens": 9, "total_tokens": 26,
        })
        self.assertEqual(error_event["cost"], 0.0042)
        self.assertEqual(error_event["finish_reason"], "tool_calls")
        self.assertEqual(error_event["offered_calls"], 1)
        self.assertEqual(error_event["error_category"], "invalid_arguments")
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_live_text_response_stops_with_safe_diagnostics(self):
        live = replace(self.config, model="fixture-model", output_parameter="max_tokens")
        requests = []

        def fake_transport(request, *, timeout):
            requests.append(request)
            body = {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": "Текстовый ответ без инструмента"},
                }],
                "usage": {"prompt_tokens": 21, "completion_tokens": 7,
                          "total_tokens": 28, "cost": 0.005},
            }
            return io.BytesIO(json.dumps(body, ensure_ascii=False).encode())

        harness = Harness(live, llm=HttpLLM(live, FAKE_KEY, fake_transport))
        harness.analyze()
        self.assertEqual(harness.status, "ERROR")
        self.assertEqual(harness.model_calls, 1)
        self.assertEqual(harness.tool_calls, 0)
        self.assertEqual(len(requests), 1)
        error_event = next(event for event in harness.events if event.get("result") == "ERROR")
        self.assertEqual(error_event["finish_reason"], "stop")
        self.assertIsNone(error_event["offered_calls"])
        self.assertEqual(error_event["error_category"], "non_tool_response")
        self.assertEqual(error_event["usage"], {
            "prompt_tokens": 21, "completion_tokens": 7, "total_tokens": 28,
        })
        self.assertEqual(error_event["cost"], 0.005)
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_proposal_rejections_have_safe_categories(self):
        cases = (
            (((ToolCall("propose_changes", {}, "plan"),),), "missing_snapshot"),
            (((self.list_call,), (ToolCall("propose_changes", {"extra": "private"}, "plan"),)),
             "unexpected_arguments"),
            (((self.list_call,), (ToolCall("propose_changes", [], "plan"),)), "invalid_arguments_type"),
        )
        for responses, category in cases:
            with self.subTest(category=category):
                harness = Harness(self.config, llm=Scripted(*responses))
                harness.analyze()
                self.assertEqual(harness.status, "ERROR")
                event = next(event for event in harness.events
                             if event.get("step") == "tool_result" and event.get("result") == "ERROR")
                self.assertEqual(event["error_category"], category)
                self.assertNotIn("private", json.dumps(harness.events))
                self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_invalid_response_keeps_known_multiple_call_count(self):
        live = replace(self.config, model="fixture-model", output_parameter="max_tokens")
        requests = []

        def fake_transport(request, *, timeout):
            requests.append(request)
            body = {
                "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                    {"id": "call-1", "type": "function",
                     "function": {"name": "list_deals", "arguments": "{}"}},
                    {"id": "call-2", "type": "function",
                     "function": {"name": "list_deals", "arguments": "{}"}},
                ]}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            }
            return io.BytesIO(json.dumps(body).encode())

        harness = Harness(live, llm=HttpLLM(live, FAKE_KEY, fake_transport))
        harness.analyze()
        self.assertEqual(harness.status, "ERROR")
        self.assertEqual((harness.model_calls, harness.tool_calls, len(requests)), (1, 2, 1))
        error_event = next(event for event in harness.events if event.get("result") == "ERROR")
        self.assertEqual(error_event["offered_calls"], 2)
        self.assertEqual(error_event["error_category"], "invalid_tool_calls")
        self.assertEqual(error_event["finish_reason"], "tool_calls")
        self.assertEqual(crm.list_deals(self.path), self.initial)

    def test_g04_mock_does_not_use_secrets_or_network(self):
        with patch.dict("os.environ", {"AI_SECRETS_FILE": "fixture.invalid.env", "LLM_LIVE": "1"}), \
                patch("src.harness.load_live_credentials") as credentials, \
                patch("src.llm.urllib.request.build_opener") as network:
            self.assertFalse(config.load_config().live)
            harness = Harness(self.config)
            harness.analyze()
        credentials.assert_not_called()
        network.assert_not_called()
        self.assertEqual(harness.status, "WAIT_APPROVAL")

    def test_g04_oversized_payload_stops_before_transport(self):
        prompt = self.path.with_name("prompt.md")
        prompt.write_text("Z" * (32 * 1024), encoding="utf-8")
        live = replace(self.config, prompt_path=prompt, model="fixture-model", output_parameter="max_tokens")
        with patch("src.llm.urllib.request.build_opener") as opener:
            harness = Harness(live, llm=HttpLLM(live, FAKE_KEY))
            harness.analyze()
        opener.return_value.open.assert_not_called()
        self.assertEqual((harness.status, harness.model_calls), ("ERROR", 0))

    def test_g04_credential_loader_uses_selected_fixture_key(self):
        fixture = self.path.with_name("fixture.env")
        fixture.write_text(f'FIXTURE_KEY="{FAKE_KEY}"\nOTHER_KEY=unused\n', encoding="utf-8")
        env = {
            "LLM_LIVE": "1", "AI_SECRETS_ROOT": str(fixture.parent),
            "AI_SECRETS_FILE": str(fixture), "LLM_KEY_NAME": "FIXTURE_KEY",
            "LLM_ENDPOINT": FIXTURE_ENDPOINT,
            "LLM_ALLOWED_ENDPOINTS": FIXTURE_ENDPOINT,
            "LLM_MODEL": "fixture-model", "LLM_OUTPUT_PARAMETER": "max_tokens",
        }
        with patch.dict("os.environ", env, clear=True):
            live_config = config.load_config(live=True)
            self.assertEqual(config.load_live_credentials(live_config), FAKE_KEY)
            fixture.write_text("OTHER_KEY=unused\n", encoding="utf-8")
            with self.assertRaises(config.ConfigError):
                config.load_live_credentials(live_config)

    def test_g04_live_requires_gate_and_allowed_endpoint(self):
        with patch.dict("os.environ", {"LLM_LIVE": "0"}, clear=True):
            with self.assertRaises(config.ConfigError):
                config.load_config(live=True)
        env = {
            "LLM_LIVE": "1", "AI_SECRETS_ROOT": str(self.path.parent),
            "AI_SECRETS_FILE": str(self.path), "LLM_KEY_NAME": "FIXTURE_KEY",
            "LLM_ENDPOINT": "https://example.invalid/v1/chat/completions",
            "LLM_ALLOWED_ENDPOINTS": FIXTURE_ENDPOINT,
            "LLM_MODEL": "fixture-model", "LLM_OUTPUT_PARAMETER": "max_tokens",
        }
        with patch.dict("os.environ", env, clear=True):
            with self.assertRaises(config.ConfigError):
                config.load_config(live=True)

    def test_g04_live_requires_all_external_configuration(self):
        with patch.dict("os.environ", {"LLM_LIVE": "1"}, clear=True):
            with self.assertRaises(config.ConfigError):
                config.load_config(live=True)

    def test_g04_live_rejects_secret_file_outside_configured_root(self):
        root = self.path.parent / "secrets"
        root.mkdir()
        outside = self.path.parent / "outside.env"
        outside.write_text("FIXTURE_KEY=fixture-only-key-123\n", encoding="utf-8")
        env = {
            "LLM_LIVE": "1", "AI_SECRETS_ROOT": str(root),
            "AI_SECRETS_FILE": str(outside), "LLM_KEY_NAME": "FIXTURE_KEY",
            "LLM_ENDPOINT": FIXTURE_ENDPOINT,
            "LLM_ALLOWED_ENDPOINTS": FIXTURE_ENDPOINT,
            "LLM_MODEL": "fixture-model", "LLM_OUTPUT_PARAMETER": "max_tokens",
        }
        with patch.dict("os.environ", env, clear=True):
            with self.assertRaises(config.ConfigError):
                config.load_config(live=True)

    def test_g04_live_rejects_secret_file_inside_repository(self):
        inside = config.ROOT / "fixture-secrets.env"
        inside.write_text("FIXTURE_KEY=fixture-only-key-123\n", encoding="utf-8")
        self.addCleanup(lambda: inside.unlink(missing_ok=True))
        env = {
            "LLM_LIVE": "1", "AI_SECRETS_ROOT": str(config.ROOT),
            "AI_SECRETS_FILE": str(inside), "LLM_KEY_NAME": "FIXTURE_KEY",
            "LLM_ENDPOINT": FIXTURE_ENDPOINT,
            "LLM_ALLOWED_ENDPOINTS": FIXTURE_ENDPOINT,
            "LLM_MODEL": "fixture-model", "LLM_OUTPUT_PARAMETER": "max_tokens",
        }
        with patch.dict("os.environ", env, clear=True):
            with self.assertRaises(config.ConfigError):
                config.load_config(live=True)

    def test_g04_live_rejects_http_allowed_endpoint(self):
        http_endpoint = "http://fixture.example/v1/chat/completions"
        env = {
            "LLM_LIVE": "1", "AI_SECRETS_ROOT": str(self.path.parent),
            "AI_SECRETS_FILE": str(self.path), "LLM_KEY_NAME": "FIXTURE_KEY",
            "LLM_ENDPOINT": http_endpoint,
            "LLM_ALLOWED_ENDPOINTS": http_endpoint,
            "LLM_MODEL": "fixture-model", "LLM_OUTPUT_PARAMETER": "max_tokens",
        }
        with patch.dict("os.environ", env, clear=True):
            with self.assertRaises(config.ConfigError):
                config.load_config(live=True)


if __name__ == "__main__":
    unittest.main()
