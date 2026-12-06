# gsim

Simulations of rhombohedral multilayer graphene, with optional Bernal stacking
faults, in an in-plane magnetic field: band structures, edge-state
probability densities, energy gaps under disorder, density of states and
trigonal warping.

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
gsim check configs/example.toml                    # validate without running
gsim --help
```

`python -m gsim` works the same as `gsim`.

## Develop

```bash
uv run pytest
```

Code lives in `src/gsim/`. `scripts/` holds standalone scripts that are not
part of the package.
