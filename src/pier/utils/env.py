import os
import re

_TEMPLATE_PATTERN = re.compile(r"\$\{([^}:]+)(?::-(.*))?\}")
_LEGACY_SENSITIVE_KEY_RE = re.compile(
    r"(KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|AUTH)", re.IGNORECASE
)
_SENSITIVE_KEY_RE = re.compile(
    r"SECRET|TOKEN|PASSWORD|CREDENTIAL|"
    r"(?:^|[_-])(?:KEY|APIKEY|ACCESSKEY|PRIVATEKEY|AUTH|AUTHORIZATION)(?:[_-]|$)",
    re.IGNORECASE,
)
_LEGACY_REDACTION = re.compile(r"(?:\*{4}|.{4}\*{4}.{3})", re.DOTALL)
_TRUE_BOOL_VALUES = frozenset({"true", "1", "yes"})
_FALSE_BOOL_VALUES = frozenset({"false", "0", "no"})


def parse_bool_env_value(
    value: str | bool | None,
    *,
    name: str = "value",
    default: bool | None = None,
) -> bool:
    """Parse a string environment-style boolean value."""
    if value is None:
        if default is not None:
            return default
        raise ValueError(f"Invalid value for '{name}': expected bool, got None")

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_BOOL_VALUES:
            return True
        if normalized in _FALSE_BOOL_VALUES:
            return False
        raise ValueError(
            f"Invalid value for '{name}': cannot parse '{value}' as bool "
            f"(expected true/false/1/0/yes/no)"
        )

    raise ValueError(
        f"Invalid value for '{name}': expected bool, got {value.__class__.__name__}"
    )


def is_env_template(value: str) -> bool:
    """Return True if ``value`` is an env var template like ``${VAR}`` or ``${VAR:-default}``."""
    return bool(_TEMPLATE_PATTERN.fullmatch(value))


def is_sensitive_env_key(key: str) -> bool:
    return bool(_SENSITIVE_KEY_RE.search(key))


def redact_sensitive_value(value: str) -> str:
    if len(value) <= 8:
        return "****"
    return value[:4] + "****" + value[-3:]


def _is_legacy_redacted_env_value(key: str, value: str) -> bool:
    return bool(
        _LEGACY_SENSITIVE_KEY_RE.search(key) and _LEGACY_REDACTION.fullmatch(value)
    )


def templatize_sensitive_env(env: dict[str, str]) -> dict[str, str]:
    """Persist sensitive environment values as host references."""
    return {
        key: f"${{{key}}}"
        if not is_env_template(value)
        and (is_sensitive_env_key(key) or _is_legacy_redacted_env_value(key, value))
        else value
        for key, value in env.items()
    }


def sanitize_env_assignment(value: str) -> str:
    if "=" not in value:
        return value

    key, raw_value = value.split("=", 1)
    key = key.strip()
    raw_value = raw_value.strip()
    if not is_sensitive_env_key(key):
        return f"{key}={raw_value}"
    if is_env_template(raw_value):
        return f"{key}={raw_value}"
    if os.environ.get(key) == raw_value:
        return f"{key}=${{{key}}}"
    return f"{key}={redact_sensitive_value(raw_value)}"


def resolve_env_vars(env_dict: dict[str, str]) -> dict[str, str]:
    """
    Resolve environment variable templates in a dictionary.

    Templates like "${VAR_NAME}" are replaced with values from os.environ.
    Use "${VAR_NAME:-default}" to provide a default when the variable is unset.
    Redactions from older saved configs require a fresh value from the host.
    Other literal values are passed through unchanged.

    Args:
        env_dict: Dictionary with potentially templated values

    Returns:
        Dictionary with resolved values

    Raises:
        ValueError: If a required environment variable is not found and no default
    """
    resolved = {}

    for key, value in env_dict.items():
        if _is_legacy_redacted_env_value(key, value):
            supplied = os.environ.get(key)
            if supplied is None or supplied == value:
                raise ValueError(
                    f"Environment variable '{key}' was redacted in the saved config. "
                    "Set it in the host environment before resuming."
                )
            resolved[key] = supplied
            continue

        match = _TEMPLATE_PATTERN.fullmatch(value)
        if match:
            var_name = match.group(1)
            default = match.group(2)
            if var_name in os.environ:
                resolved[key] = os.environ[var_name]
            elif default is not None:
                resolved[key] = default
            else:
                raise ValueError(
                    f"Environment variable '{var_name}' not found in host environment"
                )
        else:
            # Literal value
            resolved[key] = value

    return resolved


def get_required_host_vars(
    env_dict: dict[str, str],
) -> list[tuple[str, str | None]]:
    """Extract host environment variable names referenced by templates.

    Returns a list of (var_name, default_or_None) for each ``${VAR}`` or
    ``${VAR:-default}`` entry.  Literal values are excluded.

    Args:
        env_dict: Dictionary with potentially templated values

    Returns:
        List of (var_name, default_value_or_None) tuples
    """
    result: list[tuple[str, str | None]] = []

    for key, value in env_dict.items():
        if _is_legacy_redacted_env_value(key, value):
            result.append((key, None))
            continue

        match = _TEMPLATE_PATTERN.fullmatch(value)
        if match:
            var_name = match.group(1)
            default = match.group(2)  # None when no :- clause
            result.append((var_name, default))

    return result
