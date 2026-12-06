"""Turn a Config into the objects the simulation uses."""

import numpy as np

from gsim import utils
from gsim.config.schema import Config
from gsim.ham import DisorderType, Hamiltonian


def make_hamiltonian(cfg: Config) -> Hamiltonian:
    """
    Build the Hamiltonian described by cfg. Seeds numpy's global random
    generator first if disorder.seed is set, so disorder is reproducible.
    """
    h, dis = cfg.hamiltonian, cfg.disorder
    if dis.seed is not None:
        np.random.seed(dis.seed)
    return Hamiltonian(
        n=h.n,
        q=np.array(h.q, dtype=float),
        hop=np.array(h.hop, dtype=float),
        mag=np.array(h.mag, dtype=float),
        onsite=h.onsite,
        d=h.d,
        disorder_type=DisorderType[dis.type.upper()],
        disorder_strength=dis.strength,
        bernal_fault=h.bernal_layer is not None,
        bernal_layer=h.bernal_layer if h.bernal_layer is not None else 2,
        extra_hop=h.extra_hop,
        mag_dep=h.mag_dep,
    )


_THRESHOLDS = {
    "soliton_threshold": utils.soliton_threshold,
    "soliton_collision_threshold": utils.soliton_collision_threshold,
    "zero_energy_threshold": utils.zero_energy_threshold,
}


def resolve_bx(cfg: Config, ham: Hamiltonian) -> list[float]:
    """
    B_x values to run at, in T. Named thresholds are computed from ham.
    With no sweep, this is just hamiltonian.mag[0].
    """
    if not cfg.sweep.bx:
        return [float(cfg.hamiltonian.mag[0])]
    return [
        float(_THRESHOLDS[v](ham)) if isinstance(v, str) else float(v)
        for v in cfg.sweep.bx
    ]
