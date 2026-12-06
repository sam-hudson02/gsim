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

    def evals_at(
        self, qx: np.ndarray, qy: np.ndarray, chunk: int = 2048
    ) -> np.ndarray:
        """
        Eigenvalues at many momenta at once, without changing ham.q.

        Every q-dependent term of the Hamiltonian is affine in q, so
        H(q) = H0 + qx * Hx + qy * Hy exactly. H0, Hx and Hy are built once
        and the matrices are diagonalised in batches.
        Args:
            qx, qy: Momenta in 1/m, any matching shape.
            chunk: Matrices per batch, to bound memory use.
        Returns:
            np.ndarray: Eigenvalues in eV, shape qx.shape + (2n,), ascending.
        """
        ham = self.ham
        qx, qy = np.broadcast_arrays(np.asarray(qx, float), np.asarray(qy, float))
        saved_q = ham.q
        scale = ham.qc
        try:
            h0 = ham.update_q(np.array([0.0, 0.0])).copy()
            hx = (ham.update_q(np.array([scale, 0.0])) - h0) / scale
            hy = (ham.update_q(np.array([0.0, scale])) - h0) / scale
        finally:
            ham.update_q(saved_q)

        flat_x, flat_y = qx.ravel(), qy.ravel()
        out = np.empty((flat_x.size, 2 * ham.n))
        for start in range(0, flat_x.size, chunk):
            sl = slice(start, start + chunk)
            batch = (
                h0
                + flat_x[sl, None, None] * hx
                + flat_y[sl, None, None] * hy
            )
            out[sl] = np.linalg.eigvalsh(batch)
        return out.reshape(qx.shape + (2 * ham.n,))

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
