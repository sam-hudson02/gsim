"""Numerical calculations on a Hamiltonian.

Every method returns a result object from results.py. Nothing here plots or
writes files; see plotting.py for that.
"""

import copy
from concurrent.futures import as_completed

import numpy as np
from alive_progress import alive_bar
from scipy.constants import Boltzmann as kB_SI
from scipy.constants import e as eC
from scipy.constants import hbar as hbar_SI

from gsim import utils

from gsim.ham import DisorderType, Hamiltonian
from gsim.results import (
    BandStructure,
    DensityOfStates,
    EnergyGapSweep,
    EvalsComparison,
    LdosMap,
    LocalDensityOfStates,
    RunInfo,
    States,
    TrigWarp,
)
from gsim.solvers import Solver

# q-spacing, in units of q_c, of the grid diagonalised for the LDOS. Bands
# are smooth on this scale; the LDOS interpolates between grid points.
COARSE_DQ_QC = 0.04


class Simulation:
    def __init__(self, ham: Hamiltonian):
        self.ham = ham
        self.solver = Solver(ham)

    def band_structure(self, samples: int, max_qx_qc: float = 1.5) -> BandStructure:
        energies = np.zeros((samples, 2 * self.ham.n))
        max_qx = max_qx_qc * self.ham.qc
        qxs = np.linspace(0, max_qx, samples)
        with alive_bar(samples, title="Computing bands") as bar:
            for i, qx in enumerate(qxs):
                q = np.array([qx, 0])
                matrix = self.ham.update_q(q)
                evals = np.linalg.eigvalsh(matrix)
                energies[i, :] = np.sort(evals) / self.ham.hop[1]
                bar()
        return BandStructure(
            info=RunInfo.from_ham(self.ham),
            qx=qxs / self.ham.qc,
            energies=energies,
        )

    def eg_disorder(
        self, max_disorder_strength: float = 10, samples: int = 20
    ) -> EnergyGapSweep:
        strengths = []
        onsite_mean, onsite_err = [], []
        hopping_mean, hopping_err = [], []
        for i in range(11):
            disorder_strength = (max_disorder_strength / 10) * i
            egs_onsite: list[float] = []
            egs_hopping: list[float] = []
            for _ in range(samples):
                self.ham.update_disorder(
                    disorder_type=DisorderType.ONSITE,
                    disorder_strength=disorder_strength,
                )
                egs_onsite.append(self.solver.egap())
                self.ham.update_disorder(
                    disorder_type=DisorderType.HOPPING,
                    disorder_strength=disorder_strength,
                )
                egs_hopping.append(self.solver.egap())

            strengths.append(disorder_strength)

            mean_onsite = float(np.mean(egs_onsite))
            onsite_mean.append(mean_onsite)
            onsite_err.append(float(np.std(egs_onsite)) / np.sqrt(samples))
            print(
                f"Onsite Disorder Strength: {disorder_strength} eV, Mean EG: {mean_onsite} eV"
            )

            mean_hopping = float(np.mean(egs_hopping))
            hopping_mean.append(mean_hopping)
            hopping_err.append(float(np.std(egs_hopping)) / np.sqrt(samples))
            print(
                f"Hopping Disorder Strength: {disorder_strength} eV, Mean EG: {mean_hopping} eV"
            )
        return EnergyGapSweep(
            info=RunInfo.from_ham(self.ham),
            disorder_strengths=np.array(strengths),
            onsite_mean=np.array(onsite_mean),
            onsite_err=np.array(onsite_err),
            hopping_mean=np.array(hopping_mean),
            hopping_err=np.array(hopping_err),
        )

    def edge_states(self) -> States:
        vecs, energies = self.solver.zero_energy_states()
        return States(info=RunInfo.from_ham(self.ham), vecs=vecs, energies=energies)

    def compare_evals(
        self, max_disorder_strength: float = 50, samples: int = 200, passes: int = 400
    ) -> EvalsComparison:
        collected_evals = []
        disorder_strengths = []
        with alive_bar(samples * passes, title="Collecting eigenvalues") as bar:
            for i in range(samples):
                group = []
                disorder_strength = (max_disorder_strength / samples) * i
                for _ in range(passes):
                    self.ham.update_disorder(disorder_strength=disorder_strength)
                    evals = self.solver.evals()
                    group.extend(evals)
                    bar()
                collected_evals.append(group)
                disorder_strengths.append(disorder_strength)
        return EvalsComparison(
            info=RunInfo.from_ham(self.ham),
            disorder_strengths=disorder_strengths,
            evals=collected_evals,
        )

    def dos(
        self,
        energy_range: float = 1.0,
        steps: int = 500,
        r: int = 1,
        max_q_qc: float | None = None,
        q_steps: int = 301,
        broadening: float = 0.02,
    ) -> DensityOfStates:
        """
        Density of states averaged over r disorder realisations.

        Integrates over a square 2D grid of in-plane momenta,
        g(eps) = sum_n integral d^2q / (2 pi)^2  delta(eps - eps_n(q)),
        with each delta function broadened into a Gaussian. One spin and
        one valley are counted.

        Args:
            energy_range: Energies from -energy_range to +energy_range, in
                units of gamma_1.
            steps: Number of energy points.
            r: Number of disorder realisations. Each realisation is fixed
                for the whole q-grid.
            max_q_qc: Half-width of the q-grid in units of q_c, before
                adding the largest field shift of any layer. Defaults to
                energy_range + 2, which contains every state in the window.
            q_steps: Grid points per q axis. The level spacing between
                neighbouring points is about (2 * max_q_qc / q_steps) gamma_1;
                keep it at or below `broadening` or the DOS will ripple.
            broadening: Gaussian standard deviation, in units of gamma_1.
        Returns:
            DensityOfStates with energies in units of gamma_1 and the DOS
            in units of 1 / (gamma_1 a^2), a the lattice constant.
        """
        ham = self.ham
        gamma_1 = ham.hop[1]
        if max_q_qc is None:
            max_q_qc = energy_range + 2

        # In-plane field shifts each layer's momentum by up to e z B / hbar;
        # widen the grid so shifted states stay inside it.
        z_max = (ham.n - 1) / 2 * ham.d
        field_shift = eC * z_max * np.linalg.norm(ham.mag) / hbar_SI
        q_max = max_q_qc * ham.qc + field_shift
        qs = np.linspace(-q_max, q_max, q_steps)
        qx, qy = np.meshgrid(qs, qs, indexing="ij")
        cell = ((qs[1] - qs[0]) * ham.a) ** 2 / (2 * np.pi) ** 2

        es = np.linspace(-energy_range, energy_range, steps)
        total = np.zeros(steps)
        with alive_bar(r, title="Calculating DOS") as bar:
            for _ in range(r):
                if ham.disorder_type != DisorderType.NONE:
                    ham.update_disorder()
                evals = self.solver.evals_at(qx, qy) / gamma_1
                total += broadened_histogram(evals.ravel(), None, es, broadening)
                bar()
        dos_values = total * cell / r
        return DensityOfStates(
            info=RunInfo.from_ham(ham), energies=es, dos=dos_values, max_e=energy_range
        )

    def ldos(
        self,
        energy_range: float = 100.0,
        steps: int = 401,
        layer: int = 0,
        broadening: float = 2.0,
        temperature: float = 4.2,
        r: int = 1,
        max_q_qc: float | None = None,
        q_steps: int | None = None,
    ) -> LocalDensityOfStates:
        """
        Local density of states on one layer, as measured by scanning
        tunnelling spectroscopy (dI/dV) with the tip over that layer.

        rho_l(E) = sum_n integral d^2q / (2 pi)^2  w_nl(q) delta(E - E_n(q)),
        where w_nl = |psi_n(A_l)|^2 + |psi_n(B_l)|^2 is state n's weight on
        layer l. Each delta function becomes a Gaussian of width
        `broadening` (disorder, instrument), then the result is convolved
        with -df/dE at `temperature` (the thermal smearing of a tunnelling
        measurement). Summed over every layer this is the DOS. One spin and
        one valley are counted.

        Args:
            energy_range: Energies from -energy_range to +energy_range, meV.
            steps: Number of energy points.
            layer: Layer under the tip; 0 is the outer layer on one side,
                n - 1 the outer layer on the other.
            broadening: Gaussian standard deviation, meV.
            temperature: Temperature in K; 0 for none.
            r: Number of disorder realisations to average.
            max_q_qc: Half-width of the q-grid in units of q_c, before
                adding the largest field shift. Defaults to
                1.2 + energy_range / gamma_1, which contains every state in
                the window, including the surface band out to q ~ q_c.
            q_steps: Points per q axis of the grid that is diagonalised.
                Defaults to a spacing of COARSE_DQ_QC q_c. The bands are
                then interpolated onto a finer grid, fine enough for the
                broadening, before they are binned.
        Returns:
            LocalDensityOfStates, energies in meV and LDOS in 1 / (eV a^2).
        """
        ham = self.ham
        if not 0 <= layer < ham.n:
            raise ValueError(f"layer must be in [0, {ham.n - 1}], got {layer}")
        gamma_1_mev = ham.hop[1] * 1e3
        kT = kB_SI * temperature / eC * 1e3  # meV
        if max_q_qc is None:
            max_q_qc = 1.2 + energy_range / gamma_1_mev

        # Diagonalise on a coarse grid that resolves the band shapes, then
        # interpolate onto a fine grid whose spacing keeps the energy step
        # between neighbouring points below the smearing (bands disperse at
        # up to ~gamma_1 per q_c), so the result does not ripple.
        z_max = (ham.n - 1) / 2 * ham.d
        field_shift = eC * z_max * np.linalg.norm(ham.mag) / hbar_SI
        q_max = max_q_qc * ham.qc + field_shift
        if q_steps is None:
            q_steps = int(np.ceil(2 * q_max / (COARSE_DQ_QC * ham.qc))) + 1
        qs = np.linspace(-q_max, q_max, q_steps)
        dq = qs[1] - qs[0]
        smearing = np.hypot(broadening, 1.5 * kT)
        refine = max(1, int(np.ceil((dq / ham.qc) * gamma_1_mev / smearing)))
        qx, qy = np.meshgrid(qs, qs, indexing="ij")
        cell = ((dq / refine) * ham.a) ** 2 / (2 * np.pi) ** 2

        es = np.linspace(-energy_range, energy_range, steps)
        sites = [2 * layer, 2 * layer + 1]
        smearer = Smearer(es, broadening, kT)
        for _ in range(r):
            if ham.disorder_type != DisorderType.NONE:
                ham.update_disorder()
            energies, weights = self.solver.weights_at(qx, qy, sites)
            for e_fine, w_fine in zip(
                interpolated_samples(energies * 1e3, refine),
                interpolated_samples(weights, refine),
            ):
                smearer.add(e_fine, w_fine)
        # per meV -> per eV
        ldos = smearer.result() * cell / r * 1e3
        return LocalDensityOfStates(
            info=RunInfo.from_ham(ham),
            energies=es,
            ldos=ldos,
            layer=layer,
            broadening=broadening,
            temperature=temperature,
        )

    def ldos_field_map(
        self, bx_values, executor=None, progress=None, **ldos_args
    ) -> LdosMap:
        """
        Local density of states at each B_x in bx_values (T), B_y fixed.
        Characteristic fields of the stack that fall inside the range are
        returned with the map. The Hamiltonian is not changed.

        Args:
            executor: concurrent.futures executor to spread the columns
                over (e.g. a ProcessPoolExecutor); None runs them here.
            progress: Called as progress(done, total) as columns finish.
            ldos_args: Passed on to ldos().
        """
        bx_values = [float(b) for b in bx_values]
        by = float(self.ham.mag[1])
        columns = [{"mag": (bx, by)} for bx in bx_values]
        rows, first = self._ldos_columns(columns, executor, progress, ldos_args)
        lo, hi = min(bx_values), max(bx_values)
        return LdosMap(
            info=first.info,
            axis="bx",
            values=tuple(bx_values),
            energies=first.energies,
            ldos=rows,
            layer=first.layer,
            broadening=first.broadening,
            temperature=first.temperature,
            thresholds={
                k: v for k, v in characteristic_fields(self.ham).items() if lo <= v <= hi
            },
        )

    def ldos_fault_map(
        self, layers, executor=None, progress=None, **ldos_args
    ) -> LdosMap:
        """
        Local density of states with the stacking fault at each position in
        layers (fault between layers m and m + 1; None for no fault). The
        Hamiltonian is not changed. executor, progress and ldos_args as for
        ldos_field_map.
        """
        columns = [{"fault": m} for m in layers]
        rows, first = self._ldos_columns(columns, executor, progress, ldos_args)
        return LdosMap(
            info=RunInfo.from_ham(self.ham),
            axis="fault",
            values=tuple(layers),
            energies=first.energies,
            ldos=rows,
            layer=first.layer,
            broadening=first.broadening,
            temperature=first.temperature,
            thresholds={},
        )

    def _ldos_columns(self, columns, executor, progress, ldos_args):
        """
        One ldos() per column, each on its own copy of the Hamiltonian with
        the column's change applied. Each column gets a seed drawn here from
        numpy's global generator, so a seeded run gives the same map
        whether the columns run here or in worker processes.
        """
        seeds = np.random.randint(0, 2**31, size=len(columns))
        jobs = [(self.ham, col, int(seed), ldos_args) for col, seed in zip(columns, seeds)]
        results = [None] * len(jobs)
        if executor is None:
            done_iter = ((i, _ldos_column(*job)) for i, job in enumerate(jobs))
        else:
            futures = {executor.submit(_ldos_column, *job): i for i, job in enumerate(jobs)}
            done_iter = ((futures[f], f.result()) for f in as_completed(futures))
        with alive_bar(len(jobs), title="LDOS map") as bar:
            for count, (i, result) in enumerate(done_iter, start=1):
                results[i] = result
                bar()
                if progress is not None:
                    progress(count, len(jobs))
        return np.array([r.ldos for r in results]), results[0]

    def prob_edge(
        self, ham: Hamiltonian | None = None, start: int = 0, end: int = 1
    ) -> States:
        """
        States near zero energy at q = 0: pairs start..end (inclusive), as
        returned by Solver.zero_energy_states. Uses this simulation's
        Hamiltonian unless another is given.
        """
        ham = ham if ham is not None else self.ham
        ham.update_q(np.array([0.0, 0.0]))
        vecs, energies = Solver(ham).zero_energy_states(start, end)
        return States(info=RunInfo.from_ham(ham), vecs=vecs, energies=energies)

    def trig_warp(
        self,
        ham: Hamiltonian,
        band_index: int | None = None,
        points: int = 500,
        max_q_qc: float = 1.5,
    ) -> TrigWarp:
        qxs = np.linspace(-max_q_qc * self.ham.qc, max_q_qc * self.ham.qc, points)
        qys = np.linspace(-max_q_qc * self.ham.qc, max_q_qc * self.ham.qc, points)
        qx_grid, qy_grid = np.meshgrid(qxs, qys, indexing="ij")
        energies = Solver(ham).evals_at(qx_grid, qy_grid)
        if band_index is None:
            # take lowest energy as band index
            band_index = ham.n
        return TrigWarp(
            info=RunInfo.from_ham(self.ham),
            qx=qxs / self.ham.qc,
            qy=qys / self.ham.qc,
            energies=energies,
            band_index=band_index,
        )


def _ldos_column(ham: Hamiltonian, change: dict, seed: int, ldos_args: dict):
    """
    ldos() on a copy of ham with change applied: {"mag": (bx, by)} or
    {"fault": m}. Top level so worker processes can run it.
    """
    ham = copy.deepcopy(ham)
    np.random.seed(seed)
    if "mag" in change:
        ham.update_mag(np.array(change["mag"], float))
    if "fault" in change:
        ham.update_fault(change["fault"])
    return Simulation(ham).ldos(**ldos_args)


def characteristic_fields(ham: Hamiltonian) -> dict[str, float]:
    """
    Soliton, soliton-collision and zero-energy fields (T) of ham's stack,
    leaving out those that do not exist for it (fewer than 2 layers; no
    fault, or a fault at the centre, for the collision).
    """
    if ham.n < 2:
        return {}
    out = {
        "soliton_threshold": float(utils.soliton_threshold(ham)),
        "zero_energy_threshold": float(utils.zero_energy_threshold(ham)),
    }
    if ham.bernal_fault and ham.bernal_layer + 1 != (ham.n - 1) / 2:
        out["soliton_collision_threshold"] = float(utils.soliton_collision_threshold(ham))
    return out


class Smearer:
    """
    Smoothed density of energy samples on evenly spaced energies `es`:
    sum_i w_i K(e - s_i), K a Gaussian of standard deviation sigma,
    convolved with the thermal kernel -df/dE = 1 / (4 kT cosh^2(E / 2kT))
    when kT > 0. Units: per unit of the samples' energy.

    Samples are added in batches (add) and binned onto a fine internal grid,
    with bins much narrower than the smearing so binning adds no visible
    smoothing; result() smooths once and interpolates onto es. The window is
    padded so samples just outside it still contribute.
    """

    def __init__(self, es: np.ndarray, sigma: float, kT: float = 0.0):
        self.es = es
        width = min(sigma, 2 * kT) if kT > 0 else sigma
        pad = 5 * sigma + (12 * kT if kT > 0 else 0)
        self.lo = es[0] - pad
        n_bins = int(np.ceil((es[-1] + pad - self.lo) / (width / 10)))
        self.de = (es[-1] + pad - self.lo) / n_bins
        self.counts = np.zeros(n_bins)

        half = int(np.ceil(5 * sigma / self.de))
        offsets = self.de * np.arange(-half, half + 1)
        kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
        kernel /= kernel.sum()
        if kT > 0:
            half_t = int(np.ceil(12 * kT / self.de))
            offsets_t = self.de * np.arange(-half_t, half_t + 1)
            thermal = 1 / np.cosh(offsets_t / (2 * kT)) ** 2
            kernel = np.convolve(kernel, thermal / thermal.sum())
        self.kernel = kernel

    def add(self, samples: np.ndarray, weights: np.ndarray | None = None) -> None:
        index = np.floor((samples.ravel() - self.lo) / self.de).astype(np.int64)
        inside = (index >= 0) & (index < self.counts.size)
        w = None if weights is None else weights.ravel()[inside]
        self.counts += np.bincount(index[inside], weights=w, minlength=self.counts.size)

    def result(self) -> np.ndarray:
        fine = np.convolve(self.counts, self.kernel, mode="same") / self.de
        centres = self.lo + self.de * (np.arange(self.counts.size) + 0.5)
        return np.interp(self.es, centres, fine)


def broadened_histogram(
    samples: np.ndarray,
    weights: np.ndarray | None,
    es: np.ndarray,
    sigma: float,
    kT: float = 0.0,
) -> np.ndarray:
    """One-shot Smearer: the smoothed density of samples on es."""
    smearer = Smearer(es, sigma, kT)
    smearer.add(samples, weights)
    return smearer.result()


def interpolated_samples(values: np.ndarray, refine: int):
    """
    Bilinear interpolation of per-q data onto a finer grid, one sub-grid
    offset at a time.

    values has shape (nx, ny, bands), sampled on a regular q-grid. Each grid
    cell is split into refine x refine sub-cells, and the data at each
    sub-cell's centre is interpolated from the cell's four corners. Yields
    arrays of shape (nx - 1, ny - 1, bands), one per sub-cell position, so
    memory stays at one coarse grid's worth.

    Interpolating sorted eigenvalues is the standard way to sample a band
    structure finely for a density of states: bands are smooth except where
    they cross, and there the error is small next to the broadening.
    """
    v00, v10 = values[:-1, :-1], values[1:, :-1]
    v01, v11 = values[:-1, 1:], values[1:, 1:]
    for i in range(refine):
        u = (i + 0.5) / refine
        for j in range(refine):
            w = (j + 0.5) / refine
            yield (
                (1 - u) * (1 - w) * v00 + u * (1 - w) * v10
                + (1 - u) * w * v01 + u * w * v11
            )
