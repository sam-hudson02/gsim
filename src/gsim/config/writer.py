"""Write a Config back out as TOML.

Used to save the fully resolved config next to results, so every output
can be reproduced exactly. Values left as None are omitted (TOML has no
null), and reloading gives the same Config back.
"""

import json
import math
from dataclasses import fields
from typing import Any

from gsim.config.schema import Config


def to_dict(cfg: Config) -> dict[str, dict[str, Any]]:
    """Config as nested dicts of TOML-compatible values, Nones removed."""
    out = {}
    for f in fields(cfg):
        table = getattr(cfg, f.name)
        if table is None:
            continue
        out[f.name] = {
            tf.name: _plain(getattr(table, tf.name))
            for tf in fields(table)
            if getattr(table, tf.name) is not None
        }
    return out


def dumps(cfg: Config) -> str:
    """Config as TOML text, one table per section in schema order."""
    blocks = []
    for name, table in to_dict(cfg).items():
        lines = [f"[{name}]"]
        lines += [f"{key} = {_format(value)}" for key, value in table.items()]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def _plain(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _format(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)  # JSON string escapes are valid TOML
    if isinstance(value, list):
        return "[" + ", ".join(_format(v) for v in value) + "]"
    raise TypeError(f"cannot write {type(value).__name__} {value!r} as TOML")
