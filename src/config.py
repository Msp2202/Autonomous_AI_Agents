from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "crm.sqlite3"
DEFAULT_PROMPT_PATH = ROOT / "prompts" / "system.md"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    db_path: Path = DEFAULT_DB_PATH
    prompt_path: Path = DEFAULT_PROMPT_PATH
    live: bool = False
    endpoint: str = ""
    allowed_endpoints: tuple[str, ...] = ()
    model: str = ""
    output_parameter: str = ""
    secrets_root: Path | None = None
    secrets_file: Path | None = None
    key_name: str = ""
    timeout_seconds: float = 20
    max_model_calls: int = 10
    max_tool_calls: int = 20
    active_timeout_seconds: float = 120


def load_config(*, live: bool = False, max_model_calls: int = 10) -> Config:
    if not 1 <= max_model_calls <= 10:
        raise ConfigError("Лимит обращений к модели должен быть от 1 до 10")
    if not live:
        return Config(max_model_calls=max_model_calls)
    if os.environ.get("LLM_LIVE") != "1":
        raise ConfigError("Для live требуется отдельный допуск и LLM_LIVE=1")
    endpoint = required_env("LLM_ENDPOINT")
    allowed_endpoints = parse_allowed_endpoints(required_env("LLM_ALLOWED_ENDPOINTS"))
    if endpoint not in allowed_endpoints:
        raise ConfigError("LLM_ENDPOINT не входит в разрешённый список")
    validate_https_endpoint(endpoint)
    model = os.environ.get("LLM_MODEL", "")
    if not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,100}", model):
        raise ConfigError("Укажите согласованный LLM_MODEL")
    output_parameter = os.environ.get("LLM_OUTPUT_PARAMETER", "")
    if output_parameter not in ("max_tokens", "max_completion_tokens"):
        raise ConfigError("Укажите подтверждённый параметр ограничения токенов LLM_OUTPUT_PARAMETER")
    try:
        timeout = float(os.environ.get("LLM_TIMEOUT_SECONDS", "20"))
    except ValueError:
        raise ConfigError("Неверный LLM_TIMEOUT_SECONDS") from None
    if not math.isfinite(timeout) or not 0 < timeout <= 20:
        raise ConfigError("Таймаут HTTP должен быть больше 0 и не более 20 секунд")
    secrets_root, secrets_file = resolve_secrets_paths(
        required_env("AI_SECRETS_ROOT"), required_env("AI_SECRETS_FILE")
    )
    key_name = required_env("LLM_KEY_NAME")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_name):
        raise ConfigError("Укажите корректное имя ключа LLM_KEY_NAME")
    return Config(
        live=True, endpoint=endpoint, allowed_endpoints=allowed_endpoints,
        model=model, output_parameter=output_parameter, secrets_root=secrets_root,
        secrets_file=secrets_file, key_name=key_name,
        timeout_seconds=timeout, max_model_calls=max_model_calls,
    )


def load_live_credentials(config: Config | None = None) -> str:
    config = config or load_config(live=True)
    if not config.live or config.secrets_file is None or not config.key_name:
        raise ConfigError("Для live требуется полная внешняя конфигурация")
    if config.secrets_root is None:
        raise ConfigError("Для live требуется AI_SECRETS_ROOT")
    _secrets_root, secrets_file = resolve_secrets_paths(
        str(config.secrets_root), str(config.secrets_file)
    )
    try:
        lines = secrets_file.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError, ValueError, RuntimeError):
        raise ConfigError("Внешний файл .env недоступен или имеет неверный формат") from None

    values = []
    for line in lines:
        name, separator, value = line.partition("=")
        if separator and name.strip() == config.key_name:
            value = value.strip()
            if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                value = value[1:-1]
            values.append(value)
    if len(values) != 1 or not re.fullmatch(r"[!-~]{1,4096}", values[0]):
        raise ConfigError("Во внешнем .env требуется одно корректное значение согласованного ключа")
    return values[0]


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(f"Отсутствует обязательный параметр {name}")
    return value


def parse_allowed_endpoints(raw: str) -> tuple[str, ...]:
    endpoints = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not endpoints or len(set(endpoints)) != len(endpoints):
        raise ConfigError("LLM_ALLOWED_ENDPOINTS должен содержать уникальные HTTPS-адреса")
    for endpoint in endpoints:
        validate_https_endpoint(endpoint)
    return endpoints


def validate_https_endpoint(endpoint: str) -> None:
    try:
        parsed = urlsplit(endpoint)
        username, password = parsed.username, parsed.password
    except ValueError:
        raise ConfigError("Разрешён только точный HTTPS endpoint без учётных данных и query") from None
    if parsed.scheme != "https" or not parsed.netloc or username or password \
            or parsed.query or parsed.fragment:
        raise ConfigError("Разрешён только точный HTTPS endpoint без учётных данных и query")


def resolve_secrets_paths(root_value: str, file_value: str) -> tuple[Path, Path]:
    try:
        root = Path(root_value).resolve(strict=True)
        path = Path(file_value).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise ConfigError("Каталог или файл секретов недоступен") from None
    if not root.is_dir() or not path.is_file() or path.suffix.lower() != ".env":
        raise ConfigError("AI_SECRETS_ROOT и AI_SECRETS_FILE должны указывать на каталог и .env")
    if ROOT == root or ROOT in root.parents or ROOT in path.parents:
        raise ConfigError("Рабочий файл секретов не может находиться в репозитории")
    if root not in path.parents:
        raise ConfigError("AI_SECRETS_FILE должен находиться внутри AI_SECRETS_ROOT")
    return root, path
