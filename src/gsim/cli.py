"""Command-line interface.

    gsim run configs/example.toml
    gsim run configs/report/*.toml
    gsim run configs/example.toml --only dos --set dos.r=10
    gsim dos configs/example.toml --out results/
    gsim check configs/example.toml
    gsim matrix configs/example.toml --set hamiltonian.n=4
    gsim gui

Every command takes a TOML config (see configs/example.toml), any number of
``--set KEY=VALUE`` overrides, and for commands that write plots, ``--out``
to replace output.dir.
"""

from pathlib import Path
from typing import get_args, get_type_hints

import click
import numpy as np

from gsim import runner
from gsim import utils
from gsim.config import (
    CALCULATIONS,
    Config,
    ConfigError,
    dumps,
    load_config,
    make_hamiltonian,
    resolve_bx,
)

config_argument = click.argument(
    "config_path",
    metavar="CONFIG",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
set_option = click.option(
    "--set",
    "overrides",
    multiple=True,
    metavar="KEY=VALUE",
    help="Override a config value, e.g. --set hamiltonian.n=30. Repeatable.",
)
out_option = click.option(
    "--out",
    type=click.Path(file_okay=False, path_type=Path),
    help="Output directory; replaces output.dir.",
)


def _load(config_path: Path, overrides: tuple[str, ...], out: Path | None = None) -> Config:
    try:
        cfg = load_config(config_path, overrides)
    except ConfigError as e:
        raise click.ClickException(str(e)) from None
    if out is not None:
        cfg.output.dir = str(out)
    return cfg


def _run(cfg: Config, only: list[str] | None, workers: int | None = None) -> None:
    try:
        written = runner.run(cfg, only=only, log=click.echo, workers=workers)
    except ValueError as e:
        raise click.ClickException(str(e)) from None
    if written:
        click.echo(f"Wrote {len(written) - 1} plot(s); config saved to {written[-1]}")


def _dashed(name: str) -> str:
    return name.replace("_", "-")


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="gsim")
def cli() -> None:
    """Simulations of rhombohedral multilayer graphene."""
    np.set_printoptions(precision=3, suppress=True, linewidth=400)


@cli.command()
@click.argument(
    "config_paths",
    metavar="CONFIG...",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--only",
    multiple=True,
    type=click.Choice([_dashed(n) for n in CALCULATIONS]),
    help="Run just this calculation (its table must be in the config). Repeatable.",
)
@set_option
@out_option
@click.option(
    "-j",
    "--workers",
    type=click.IntRange(min=1),
    help="Worker processes for the LDOS maps. Default: GSIM_WORKERS, else half the CPUs.",
)
def run(config_paths, only, overrides, out, workers):
    """
    Run every calculation in each CONFIG over its B_x sweep and save the plots.

    Several configs run one after another, e.g. configs/report/*.toml.
    --set and --out apply to every config.
    """
    configs = [_load(path, overrides, out) for path in config_paths]  # fail early
    for path, cfg in zip(config_paths, configs):
        if len(configs) > 1:
            click.echo(f"== {path}")
        _run(cfg, [n.replace("-", "_") for n in only] or None, workers)


def _make_single(name: str) -> click.Command:
    table_type = get_args(get_type_hints(Config)[name])[0]

    @config_argument
    @set_option
    @out_option
    def command(config_path, overrides, out):
        cfg = _load(config_path, overrides, out)
        if getattr(cfg, name) is None:
            setattr(cfg, name, table_type())
        _run(cfg, [name])

    command.__doc__ = (
        f"Run only {name.replace('_', ' ')} from CONFIG. Uses the [{name}] table "
        "if present, otherwise its defaults."
    )
    return click.command(_dashed(name))(command)


for _name in CALCULATIONS:
    cli.add_command(_make_single(_name))


@cli.command()
@config_argument
@set_option
def check(config_path, overrides):
    """Validate CONFIG and print what a run would do, without running it."""
    cfg = _load(config_path, overrides)
    ham = make_hamiltonian(cfg)
    click.echo(dumps(cfg))
    click.echo(f"# calculations: {', '.join(cfg.calculations) or 'none'}")
    click.echo("# B_x values (T): " + ", ".join(f"{b:.2f}" for b in resolve_bx(cfg, ham)))
    if cfg.hamiltonian.n >= 2:
        click.echo(f"# soliton_threshold: {utils.soliton_threshold(ham):.2f} T")
        click.echo(f"# zero_energy_threshold: {utils.zero_energy_threshold(ham):.2f} T")


@cli.command()
@config_argument
@set_option
def matrix(config_path, overrides):
    """Print the Hamiltonian matrix built from CONFIG."""
    cfg = _load(config_path, overrides)
    click.echo(make_hamiltonian(cfg).matrix())


@cli.command(context_settings={"ignore_unknown_options": True})
@click.argument("streamlit_args", nargs=-1, type=click.UNPROCESSED)
def gui(streamlit_args):
    """
    Open the GUI in the browser. Needs the gui extra (uv sync --extra gui).

    Extra arguments go to `streamlit run`, e.g. gsim gui --server.port 8600.
    """
    try:
        import streamlit  # noqa: F401
    except ImportError:
        raise click.ClickException(
            "the GUI needs Streamlit: uv sync --extra gui, "
            "or uv tool install '.[gui]'"
        ) from None
    from gsim.gui import launch

    launch(list(streamlit_args))
