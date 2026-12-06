"""Numerical calculations on a Hamiltonian.

Every method returns a result object from results.py. Nothing here plots or
writes files; see plotting.py for that.
"""

import numpy as np
from alive_progress import alive_bar
from scipy.constants import e as eC
from scipy.constants import hbar as hbar_SI

from gsim.ham import DisorderType, Hamiltonian
from gsim.results import (
    BandStructure,
    DensityOfStates,
    EnergyGapSweep,
    EvalsComparison,
    RunInfo,
    States,
    TrigWarp,
)
from gsim.solvers import Solver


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
        # Histogram on a fine internal grid (bins much narrower than the
        # broadening, so binning adds no visible smoothing), smooth with a
        # Gaussian, then interpolate onto es. The window is padded by
        # 5 sigma so states just outside it still contribute.
        de = broadening / 10
        pad = 5 * broadening
        n_bins = int(np.ceil((2 * (energy_range + pad)) / de))
        edges = np.linspace(-energy_range - pad, energy_range + pad, n_bins + 1)
        centres = (edges[:-1] + edges[1:]) / 2
        de = edges[1] - edges[0]
        half = int(np.ceil(pad / de))
        offsets = de * np.arange(-half, half + 1)
        kernel = np.exp(-0.5 * (offsets / broadening) ** 2)
        kernel /= kernel.sum()

        fine = np.zeros(n_bins)
        with alive_bar(r, title="Calculating DOS") as bar:
            for _ in range(r):
                if ham.disorder_type != DisorderType.NONE:
                    ham.update_disorder()
                evals = self.solver.evals_at(qx, qy) / gamma_1
                counts, _ = np.histogram(evals, bins=edges)
                fine += np.convolve(counts, kernel, mode="same")
                bar()
        fine *= cell / (de * r)
        dos_values = np.interp(es, centres, fine)
        return DensityOfStates(
            info=RunInfo.from_ham(ham), energies=es, dos=dos_values, max_e=energy_range
        )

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
