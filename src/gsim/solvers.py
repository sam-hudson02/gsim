import numpy as np

from gsim.ham import Hamiltonian


class Solver:
    """Diagonalise a Hamiltonian and extract states near zero energy.

    The solver reads the Hamiltonian's current matrix on every call, so it
    stays valid after update_q, update_mag or update_disorder.
    """

    def __init__(self, ham: Hamiltonian):
        self.ham = ham

    def eigh(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Solve the Hamiltonian.
        Returns:
            tuple[np.ndarray, np.ndarray]: Eigenvalues (ascending), eigenvectors
            as columns.
        """
        return np.linalg.eigh(self.ham.matrix())

    def evals(self) -> np.ndarray:
        return np.linalg.eigvalsh(self.ham.matrix())

    def _affine_parts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        (H0, Hx, Hy) with H(q) = H0 + qx * Hx + qy * Hy, q in 1/m.

        Every q-dependent term of the Hamiltonian is affine in q, so three
        evaluations fix it exactly. ham.q is restored afterwards.
        """
        ham = self.ham
        saved_q = ham.q
        scale = ham.qc
        try:
            h0 = ham.update_q(np.array([0.0, 0.0])).copy()
            hx = (ham.update_q(np.array([scale, 0.0])) - h0) / scale
            hy = (ham.update_q(np.array([0.0, scale])) - h0) / scale
        finally:
            ham.update_q(saved_q)
        return h0, hx, hy

    def evals_at(
        self, qx: np.ndarray, qy: np.ndarray, chunk: int = 2048
    ) -> np.ndarray:
        """
        Eigenvalues at many momenta at once, without changing ham.q.

        Uses H(q) = H0 + qx * Hx + qy * Hy (see _affine_parts): the three
        matrices are built once and the matrices are diagonalised in batches.
        Args:
            qx, qy: Momenta in 1/m, any matching shape.
            chunk: Matrices per batch, to bound memory use.
        Returns:
            np.ndarray: Eigenvalues in eV, shape qx.shape + (2n,), ascending.
        """
        h0, hx, hy = self._affine_parts()
        qx, qy = np.broadcast_arrays(np.asarray(qx, float), np.asarray(qy, float))
        flat_x, flat_y = qx.ravel(), qy.ravel()
        out = np.empty((flat_x.size, 2 * self.ham.n))
        for start in range(0, flat_x.size, chunk):
            sl = slice(start, start + chunk)
            batch = h0 + flat_x[sl, None, None] * hx + flat_y[sl, None, None] * hy
            out[sl] = np.linalg.eigvalsh(batch)
        return out.reshape(qx.shape + (2 * self.ham.n,))

    def weights_at(
        self,
        qx: np.ndarray,
        qy: np.ndarray,
        sites: list[int],
        chunk: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Eigenvalues at many momenta, and each eigenstate's weight on a set
        of sites, sum over s in sites of |psi_s|^2.

        The weight sums |psi|^2 per state, so for degenerate states the
        total over the degenerate set does not depend on which basis the
        eigensolver picked. Quantities built from it, such as a local
        density of states, are therefore safe even where single
        eigenvectors are not (e.g. the near-zero surface-state pair).
        Args:
            qx, qy: Momenta in 1/m, any matching shape.
            sites: Matrix indices to sum over; layer i is sites 2i, 2i+1.
            chunk: Matrices per batch, to bound memory use.
        Returns:
            (energies in eV, weights), both of shape qx.shape + (2n,).
        """
        h0, hx, hy = self._affine_parts()
        qx, qy = np.broadcast_arrays(np.asarray(qx, float), np.asarray(qy, float))
        flat_x, flat_y = qx.ravel(), qy.ravel()
        size = 2 * self.ham.n
        energies = np.empty((flat_x.size, size))
        weights = np.empty((flat_x.size, size))
        for start in range(0, flat_x.size, chunk):
            sl = slice(start, start + chunk)
            batch = h0 + flat_x[sl, None, None] * hx + flat_y[sl, None, None] * hy
            evals, evecs = np.linalg.eigh(batch)
            energies[sl] = evals
            # evecs[p, site, state]: sum |amplitude|^2 over the chosen sites.
            weights[sl] = (np.abs(evecs[:, sites, :]) ** 2).sum(axis=1)
        shape = qx.shape + (size,)
        return energies.reshape(shape), weights.reshape(shape)

    def overlaps_at(
        self,
        qx: np.ndarray,
        qy: np.ndarray,
        sites: list[int],
        probes: np.ndarray,
        chunk: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Eigenvalues at many momenta, and |<probe_m | psi_n>|^2 for given
        probe states that live on a few sites, e.g. the two sublattices of
        the surface layer.

        As with weights_at, summed over a degenerate set of states n this is
        <probe|P|probe> with P the projector onto the set, so it does not
        depend on the basis the eigensolver picked.
        Args:
            qx, qy: Momenta in 1/m, any matching shape.
            sites: Matrix indices the probes live on, e.g. [0, 1] for layer 0.
            probes: Probe amplitudes on those sites, shape
                qx.shape + (len(sites), m) for m probe states per momentum.
            chunk: Matrices per batch, to bound memory use.
        Returns:
            (energies in eV, shape qx.shape + (2n,);
             overlaps, shape qx.shape + (m, 2n)).
        """
        h0, hx, hy = self._affine_parts()
        qx, qy = np.broadcast_arrays(np.asarray(qx, float), np.asarray(qy, float))
        flat_x, flat_y = qx.ravel(), qy.ravel()
        flat_p = np.asarray(probes).reshape(flat_x.size, len(sites), -1)
        size = 2 * self.ham.n
        m = flat_p.shape[-1]
        energies = np.empty((flat_x.size, size))
        overlaps = np.empty((flat_x.size, m, size))
        for start in range(0, flat_x.size, chunk):
            sl = slice(start, start + chunk)
            batch = h0 + flat_x[sl, None, None] * hx + flat_y[sl, None, None] * hy
            evals, evecs = np.linalg.eigh(batch)
            energies[sl] = evals
            # <probe_m | psi_n> = sum over sites of conj(probe) * psi.
            amp = np.einsum("psm,psn->pmn", flat_p[sl].conj(), evecs[:, sites, :])
            overlaps[sl] = np.abs(amp) ** 2
        return (
            energies.reshape(qx.shape + (size,)),
            overlaps.reshape(qx.shape + (m, size)),
        )

    def evecs(self) -> np.ndarray:
        return self.eigh()[1]

    def zero_energy_states(
        self, start: int = 0, end: int = 0
    ) -> tuple[list[np.ndarray], list[complex]]:
        """
        Get pairs of states either side of zero energy.

        Pair k is the (k+1)-th state above the middle of the spectrum and the
        (k+1)-th state below it. Pairs start..end are returned, interleaved as
        positive, negative, positive, negative, ...
        Args:
            start (int): First pair index.
            end (int): Last pair index (inclusive).
        Returns:
            tuple[list[np.ndarray], list[complex]]: Eigenvectors, eigenvalues.
        """
        evals, evecs = self.eigh()
        zero_states_vec = []
        zero_states_e = []
        middle_pos = self.ham.n
        middle_neg = self.ham.n - 1

        for i in range(start, end + 1):
            zero_states_vec.append(evecs[:, middle_pos + i])
            zero_states_vec.append(evecs[:, middle_neg - i])
            zero_states_e.append(evals[middle_pos + i])
            zero_states_e.append(evals[middle_neg - i])

        return zero_states_vec, zero_states_e

    def egap(self) -> float:
        """Energy gap between the two states closest to zero energy."""
        _, energies = self.zero_energy_states()
        return np.abs(energies[0] - energies[1])
