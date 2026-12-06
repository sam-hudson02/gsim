# gsim

Simulations of rhombohedral multilayer graphene, with optional Bernal stacking
faults, in an in-plane magnetic field: band structures, edge-state
probability densities, energy gaps under disorder, density of states,
trigonal warping, and the local density of states an STM tip would measure
on one layer, mapped against field or stacking-fault position.

## Install

```bash
uv sync                 # into the project's .venv, includes the gsim command
uv tool install .       # or: gsim on your PATH everywhere
```

## Use

Every calculation is driven by a TOML config. `configs/example.toml` lists
every option with its default.

```bash
gsim run configs/example.toml                      # every calculation in the config
gsim run configs/*.toml                            # several configs
gsim run configs/example.toml --only dos --set dos.r=10 --out results/
gsim run configs/example.toml -j 8                 # 8 worker processes for LDOS maps
gsim check configs/example.toml                    # validate without running
gsim --help
```

`python -m gsim` works the same as `gsim`.

## GUI

A browser GUI for exploring one system at a time: set the stack, field and
disorder in the sidebar and compute any plot. Plots are interactive (zoom,
pan, hover readouts; the LDOS maps add line cuts), and download as the
publication figure in PNG or PDF along with the config that made them. Configs saved from the GUI run unchanged with
`gsim run`.

```bash
uv sync --extra gui     # or: uv tool install '.[gui]'
gsim gui
```

It serves on localhost only and sends no usage statistics; extra arguments go
to `streamlit run`, e.g. `gsim gui --server.port 8600`.

Sweeps are computed in parallel worker processes, half the CPUs by default.
Set `GSIM_WORKERS` to change that, e.g. `GSIM_WORKERS=1 gsim gui` to compute
in one process.

## Develop

```bash
uv run pytest
```

Code lives in `src/gsim/`. `scripts/` holds standalone scripts that are not
part of the package.
