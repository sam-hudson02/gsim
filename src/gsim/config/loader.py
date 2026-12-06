"""Read TOML into the schema dataclasses, with type checks and overrides.

Conversion is driven by the dataclass type hints, so adding a field to the
schema is enough to make it loadable. Unknown keys are errors, so a typo
in a config file fails loudly instead of being ignored.
"""

import tomllib
import types
import typing
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, get_args, get_origin, get_type_hints

from gsim.config.schema import Config, ConfigError


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Config:
    """Load a TOML config file, apply ``key=value`` overrides, validate."""
    path = Path(path)
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from None
    return build_config(data, overrides)


def parse_config(text: str, overrides: Iterable[str] = ()) -> Config:
    """Same as load_config, from a TOML string."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid TOML: {e}") from None
    return build_config(data, overrides)


def build_config(data: dict[str, Any], overrides: Iterable[str] = ()) -> Config:
    """Build a validated Config from already-parsed TOML data."""
    for assignment in overrides:
        apply_override(data, assignment)
    return from_dict(Config, data, "")


def apply_override(data: dict[str, Any], assignment: str) -> None:
    """
    Apply one ``dotted.key=value`` override to raw config data, in place.

    The value is read as a TOML value (``30``, ``1e-3``, ``true``,
    ``[50, 0]``, ``"text"``, ``{}``); anything that is not valid TOML is
    taken as a plain string, so ``disorder.type=onsite`` works unquoted.
    Missing tables are created, so ``dos.r=5`` also turns the DOS on.
    """
    key, sep, raw = assignment.partition("=")
    key, raw = key.strip(), raw.strip()
    if not sep or not key:
        raise ConfigError(f"override {assignment!r}: expected key=value")
    parts = key.split(".")
    if any(not p for p in parts):
        raise ConfigError(f"override {assignment!r}: empty key segment")

    table = data
    for i, part in enumerate(parts[:-1]):
        table = table.setdefault(part, {})
        if not isinstance(table, dict):
            raise ConfigError(
                f"override {assignment!r}: {'.'.join(parts[: i + 1])} is not a table"
            )
    table[parts[-1]] = _parse_value(raw)


def _parse_value(raw: str) -> Any:
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        return raw


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def from_dict(cls: type, data: Any, path: str) -> Any:
    """Convert a dict into dataclass ``cls``, checking every value's type."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'}: expected a table, got {_describe(data)}")
    hints = get_type_hints(cls)
    names = [f.name for f in fields(cls)]
    for key in data:
        if key not in names:
            raise ConfigError(
                f"{_join(path, key)}: unknown key, expected one of {', '.join(names)}"
            )
    kwargs = {
        key: _convert(hints[key], value, _join(path, key)) for key, value in data.items()
    }
    obj = cls(**kwargs)
    obj.validate(path)
    return obj


def _convert(tp: Any, value: Any, path: str) -> Any:
    origin = get_origin(tp)

    if origin in (typing.Union, types.UnionType):
        options = [a for a in get_args(tp) if a is not type(None)]
        if len(options) == 1:
            # Optional[X]: report X's own error, which is more specific.
            return _convert(options[0], value, path)
        for option in options:
            try:
                return _convert(option, value, path)
            except ConfigError:
                pass
        raise ConfigError(
            f"{path}: expected {' or '.join(_type_name(o) for o in options)}, "
            f"got {_describe(value)}"
        )

    if origin is Literal:
        allowed = get_args(tp)
        if value not in allowed:
            raise ConfigError(
                f"{path}: expected one of {', '.join(map(repr, allowed))}, got {value!r}"
            )
        return value

    if is_dataclass(tp):
        return from_dict(tp, value, path)

    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list, got {_describe(value)}")
        (item,) = get_args(tp)
        return [_convert(item, v, f"{path}[{i}]") for i, v in enumerate(value)]

    if origin is tuple:
        items = get_args(tp)
        if not isinstance(value, list) or len(value) != len(items):
            raise ConfigError(
                f"{path}: expected a list of {len(items)} values, got {_describe(value)}"
            )
        return tuple(
            _convert(t, v, f"{path}[{i}]") for i, (t, v) in enumerate(zip(items, value))
        )

    if tp is bool:
        if isinstance(value, bool):
            return value
    elif tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif tp is str:
        if isinstance(value, str):
            return value
    else:
        raise TypeError(f"{path}: unsupported schema type {tp!r}")
    raise ConfigError(f"{path}: expected {_type_name(tp)}, got {_describe(value)}")


def _type_name(tp: Any) -> str:
    if get_origin(tp) is Literal:
        return "one of " + ", ".join(map(repr, get_args(tp)))
    return {bool: "a boolean", int: "an integer", float: "a number", str: "a string"}.get(
        tp, str(tp)
    )


def _describe(value: Any) -> str:
    return f"{type(value).__name__} {value!r}"
