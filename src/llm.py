from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .config import Config, ConfigError, validate_https_endpoint

MAX_PAYLOAD = 32 * 1024
MAX_RESPONSE = 64 * 1024
OUTPUT_TOKENS = 1024
VALID_FINISH_REASONS = frozenset({"tool_calls", "stop", "length", "content_filter", "function_call"})


class AdapterError(RuntimeError):
    def __init__(self, message: str, *, attempted: bool = True, offered_calls: int | None = None,
                 usage: dict | None = None, cost: float | None = None,
                 finish_reason: str | None = None, error_category: str | None = None) -> None:
        super().__init__(message)
        self.attempted = attempted
        self.offered_calls = offered_calls
        self.usage = usage
        self.cost = cost
        self.finish_reason = finish_reason
        self.error_category = error_category


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict
    call_id: str

    def message(self) -> dict:
        return {"role": "assistant", "content": None, "tool_calls": [{
            "id": self.call_id,
            "type": "function",
            "function": {"name": self.name, "arguments": json.dumps(self.arguments, ensure_ascii=False)},
        }]}


@dataclass(frozen=True)
class ModelResponse:
    calls: tuple[ToolCall, ...]
    usage: dict | None = None
    cost: float | None = None
    finish_reason: str | None = None


def require_unique_keys(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


class MockLLM:
    def complete(self, messages: list[dict], tools: list[dict], timeout: float) -> ModelResponse:
        role = messages[-1].get("role") if messages else None
        if role == "user":
            return ModelResponse((ToolCall("list_deals", {}, "mock-list"),), cost=0)
        if role == "tool":
            return ModelResponse((ToolCall("propose_changes", {}, "mock-plan"),), cost=0)
        raise AdapterError("Mock получил неподдерживаемую последовательность сообщений",
                           attempted=False, error_category="invalid_message_sequence")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HttpLLM:
    def __init__(self, config: Config, token: str, transport=None) -> None:
        try:
            validate_https_endpoint(config.endpoint)
        except ConfigError:
            raise AdapterError("Запрошен недопустимый endpoint", attempted=False) from None
        if config.endpoint not in config.allowed_endpoints:
            raise AdapterError("Запрошен недопустимый endpoint", attempted=False)
        if not config.model or config.output_parameter not in ("max_tokens", "max_completion_tokens"):
            raise AdapterError("Нужны согласованные модель и параметр токенов", attempted=False)
        self.config = config
        self.token = token
        self.transport = (
            transport if transport is not None
            else urllib.request.build_opener(NoRedirect()).open
        )

    def complete(self, messages: list[dict], tools: list[dict], timeout: float) -> ModelResponse:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "required",
            "parallel_tool_calls": False,
            self.config.output_parameter: OUTPUT_TOKENS,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(body) > MAX_PAYLOAD:
            raise AdapterError("Превышен размер запроса к модели", attempted=False)
        request = urllib.request.Request(
            self.config.endpoint, data=body, method="POST",
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
        )
        deadline = time.monotonic() + timeout
        try:
            with self.transport(request, timeout=timeout) as response:
                received = bytearray()
                while len(received) <= MAX_RESPONSE:
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    chunk = response.read1(min(8192, MAX_RESPONSE + 1 - len(received)))
                    if not chunk:
                        break
                    received.extend(chunk)
            if time.monotonic() >= deadline:
                raise TimeoutError
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            raise AdapterError(f"HTTP API вернул ошибку {code}") from None
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if isinstance(exc, TimeoutError) or (
                isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)
            ):
                raise AdapterError("Истёк таймаут HTTP") from None
            raise AdapterError("Сбой соединения с LLM API") from None
        if len(received) > MAX_RESPONSE:
            raise AdapterError("Превышен размер ответа модели")
        if self.token.encode("ascii") in received:
            raise AdapterError("Ответ модели содержит закрытое значение",
                               error_category="secret_in_response")
        response = parse_response(received)
        call = response.calls[0]
        if any(self.token in value for value in (
            call.name, call.call_id, json.dumps(call.arguments, ensure_ascii=False)
        )):
            raise AdapterError("Ответ модели содержит закрытое значение", offered_calls=1,
                               error_category="secret_in_response")
        return response


def parse_response(body: bytes) -> ModelResponse:
    offered_calls = None
    usage = None
    cost = None
    finish_reason = None
    try:
        try:
            data = json.loads(body, object_pairs_hook=require_unique_keys)
        except (ValueError, TypeError, RecursionError):
            raise AdapterError("Некорректный ответ LLM API", error_category="invalid_json") from None
        usage, cost = validated_metrics(data.get("usage"))
        choices = data["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise AdapterError("Некорректный ответ LLM API", error_category="invalid_envelope",
                               usage=usage, cost=cost)
        choice = choices[0]
        if not isinstance(choice, dict):
            raise AdapterError("Некорректный ответ LLM API", error_category="invalid_envelope",
                               usage=usage, cost=cost)
        finish_reason = validated_finish_reason(choice.get("finish_reason"))
        if finish_reason is None:
            raise AdapterError("Некорректный finish_reason", error_category="invalid_finish_reason",
                               usage=usage, cost=cost)
        if finish_reason != "tool_calls":
            raise AdapterError("Ответ не содержит инструментальный вызов",
                               error_category="non_tool_response", usage=usage, cost=cost,
                               finish_reason=finish_reason)
        message = choice.get("message")
        if not isinstance(message, dict) or "tool_calls" not in message:
            raise AdapterError("Ответ не содержит инструментальные вызовы",
                               error_category="missing_tool_calls", usage=usage, cost=cost,
                               finish_reason=finish_reason)
        calls = message["tool_calls"]
        if not isinstance(calls, list):
            raise AdapterError("Инструментальные вызовы имеют неверный формат",
                               error_category="invalid_tool_calls", usage=usage, cost=cost,
                               finish_reason=finish_reason)
        offered_calls = len(calls)
        if offered_calls != 1:
            raise AdapterError("От модели ожидался один инструментальный вызов",
                               offered_calls=offered_calls, usage=usage, cost=cost,
                               finish_reason=finish_reason, error_category="invalid_tool_calls")
        call = calls[0]
        if not isinstance(call, dict) or call.get("type") != "function" \
                or not isinstance(call.get("id"), str) \
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", call["id"]):
            raise AdapterError("Инструментальный вызов имеет неверный формат",
                               error_category="invalid_tool_call", usage=usage, cost=cost,
                               finish_reason=finish_reason)
        function = call.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) \
                or not isinstance(function.get("arguments"), str):
            raise AdapterError("Инструментальный вызов имеет неверный формат",
                               error_category="invalid_tool_call", usage=usage, cost=cost,
                               finish_reason=finish_reason)
        try:
            arguments = json.loads(function["arguments"], object_pairs_hook=require_unique_keys)
        except (ValueError, TypeError, RecursionError):
            raise AdapterError("Аргументы инструмента имеют неверный JSON",
                               error_category="invalid_arguments", usage=usage, cost=cost,
                               finish_reason=finish_reason) from None
        if not isinstance(arguments, dict):
            raise AdapterError("Аргументы инструмента имеют неверный формат",
                               error_category="invalid_arguments", usage=usage, cost=cost,
                               finish_reason=finish_reason)
        return ModelResponse((ToolCall(function["name"], arguments, call["id"]),), usage, cost,
                             finish_reason)
    except AdapterError as exc:
        if exc.offered_calls is None:
            exc.offered_calls = offered_calls
        if exc.usage is None:
            exc.usage = usage
        if exc.cost is None:
            exc.cost = cost
        if exc.finish_reason is None:
            exc.finish_reason = finish_reason
        raise
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise AdapterError("Некорректный ответ LLM API", offered_calls=offered_calls,
                           usage=usage, cost=cost, finish_reason=finish_reason,
                           error_category="invalid_envelope") from None


def validated_finish_reason(raw_reason: object) -> str | None:
    if isinstance(raw_reason, str) and raw_reason in VALID_FINISH_REASONS:
        return raw_reason
    return None


def validated_metrics(raw_usage: object) -> tuple[dict | None, float | None]:
    if not isinstance(raw_usage, dict):
        return None, None
    usage = {
        key: raw_usage[key]
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if type(raw_usage.get(key)) is int and 0 <= raw_usage[key] <= 10**9
    }
    raw_cost = raw_usage.get("cost")
    cost = raw_cost if type(raw_cost) in (int, float) and 0 <= raw_cost <= 10**9 else None
    return usage or None, cost


def object_schema(properties: dict) -> dict:
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


TOOLS = [
    {"type": "function", "function": {
        "name": "list_deals", "description": "Прочитать текущие пять сделок",
        "strict": True, "parameters": object_schema({}),
    }},
    {"type": "function", "function": {
        "name": "propose_changes", "description": "Предложить правки после чтения сделок",
        "strict": True,
        "parameters": object_schema({}),
    }},
]
