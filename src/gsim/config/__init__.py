"""Run configuration: TOML schema, loading, overrides and writing.

Typical use::

    cfg = load_config("configs/example.toml", overrides=["hamiltonian.n=30"])
    ham = make_hamiltonian(cfg)
    for bx in resolve_bx(cfg, ham): ...
    Path("run.toml").write_text(dumps(cfg))
"""

from gsim.config.build import make_hamiltonian, resolve_bx
from gsim.config.loader import apply_override, build_config, load_config, parse_config
from gsim.config.schema import CALCULATIONS, THRESHOLD_NAMES, Config, ConfigError
from gsim.config.writer import dumps, to_dict

__all__ = [
    "CALCULATIONS",
    "THRESHOLD_NAMES",
    "Config",
    "ConfigError",
    "apply_override",
    "build_config",
    "dumps",
    "load_config",
    "make_hamiltonian",
    "parse_config",
    "resolve_bx",
    "to_dict",
]
