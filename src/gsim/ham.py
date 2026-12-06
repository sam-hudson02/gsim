from enum import Enum

import numpy as np
from scipy.constants import e as eC
from scipy.constants import hbar as hbar_SI

from gsim.utils import HBAR_EV, LATTICE_CONSTANT, fermi_v


class DisorderType(Enum):
    NONE = 0
    ONSITE = 1
    HOPPING = 2
    BOTH = 3


class Hamiltonian:
    def __init__(
        self,
        n: int,
        q: np.ndarray = np.array([0.0, 0.0]),
        hop: np.ndarray = np.array([3.16, 0.381]),
        mag: np.ndarray = np.array([0.0, 0.0]),
        onsite: float = 0.0,
        d: float = 0.346e-9,
        disorder_type: DisorderType = DisorderType.NONE,
        disorder_strength: float = 0.0,
        bernal_fault: bool = False,
        bernal_layer: int = 2,
        extra_hop: bool = False,
        mag_dep: bool = True,
    ):
        self.q = q
        self.n = n
        self.d = d
        self.hop = hop
        self.mag = mag
        self.extra_hop = extra_hop
        self.onsite_energy = onsite
        self.disorder_type = disorder_type
        self.disorder_strength = disorder_strength
        self.hbar_ev = HBAR_EV
        self.onsite_disorder_array = None
        self.hopping_disorder_array = None
        self.a = LATTICE_CONSTANT
        self.v = fermi_v(self.hop[0], self.a)
        self.qc = self.hop[1] / (self.v * self.hbar_ev)
        self.bernal_fault = bernal_fault
        self.bernal_layer = bernal_layer
        self.extra_hop_terms = np.array([-0.017, 0.38, 0.14])
        self.mag_dep = mag_dep
        self._construct_matrix()

    def _get_pi(
        self,
        q: np.ndarray,
        mag: np.ndarray,
        i: float,
        mag_dep: bool = True,
    ) -> np.ndarray:
        """Compute pi term for Hamiltonian matrix.

        Args:
            q (np.ndarray): A 2D momentum vector.
            i (int): layer number.
            dag (bool): If True, compute the conjugate transpose.
        Returns:
            float: The pi term for layer n.
        """
        bx, by = mag
        qx, qy = q
        zn = (i - (self.n - 1) / 2) * self.d
        if mag_dep:
            shift = eC * zn / hbar_SI
        else:
            shift = 0
        real_part = qx + shift * by
        imag_part = qy - shift * bx
        return (real_part) + 1j * imag_part

    def _construct_matrix(self) -> np.ndarray:
        """
        Compute the n layer Hamiltonian matrix for a given momentum vector
        ,coupling parameters and magnetic field.

        Args:
            q (np.ndarray): A 2D momentum vector.

        Returns:
            np.ndarray: The Hamiltonian matrix.
        """
        self._matrix = np.zeros((2 * self.n, 2 * self.n), dtype=complex)
        for i in range(self.n):
            self.add_intralayer_hopping(i)
            if i < self.n - 1:
                self.add_interlayer_hopping(i)
            self.add_onsite_energy(i)

            if self.extra_hop:
                self.add_extra_hopping(i)

        self.add_disorder()

        if self.bernal_fault:
            self.construct_bf()

        return self._matrix

    def add_disorder(self) -> None:
        # onsite disorder
        has_onsite_disorder = (
            self.disorder_type == DisorderType.ONSITE
            or self.disorder_type == DisorderType.BOTH
        )

        has_hopping_disorder = (
            self.disorder_type == DisorderType.HOPPING
            or self.disorder_type == DisorderType.BOTH
        )

        if has_onsite_disorder:
            self.add_onsite_disorder()

        # hopping disorder
        if has_hopping_disorder:
            self.add_hopping_disorder()

    def add_onsite_disorder(self) -> None:
        if self.onsite_disorder_array is None:
            self.onsite_disorder_array = np.random.uniform(
                -self.disorder_strength, self.disorder_strength, size=self.n
            )
        for i in range(self.n):
            onsite_energy = self.onsite_disorder_array[i]
            self.add_onsite_term(i, onsite_energy, staggered=False)

    def add_hopping_disorder(self) -> None:
        if self.hopping_disorder_array is None:
            self.hopping_disorder_array = np.random.uniform(
                -self.disorder_strength, self.disorder_strength, size=self.n - 1
            )
        for i in range(self.n - 1):
            hopping_variation = self.hopping_disorder_array[i]
            self.add_interlayer_term(i, hopping_variation)

    def add_onsite_energy(self, i: int) -> None:
        self.add_onsite_term(i, self.onsite_energy, staggered=True)

    def add_intralayer_hopping(self, i: int) -> None:
        pi = self._get_pi(self.q, self.mag, i)
        self.add_intralayer_term(i, self.hbar_ev * self.v * pi)

    def add_interlayer_hopping(self, i: int) -> None:
        self.add_interlayer_term(i, self.hop[1])

    def add_extra_hopping(self, i: int) -> None:
        _, gamma_3, gamma_4 = self.extra_hop_terms
        v_3, v_4 = fermi_v(gamma_3, self.a), fermi_v(gamma_4, self.a)
        try:
            pi_half = self._get_pi(self.q, self.mag, i + 0.5, mag_dep=self.mag_dep)
            self._matrix[2 * i, 2 * i + 2] += -self.hbar_ev * v_4 * pi_half.conjugate()
            self._matrix[2 * i + 2, 2 * i] += -self.hbar_ev * v_4 * pi_half
            self._matrix[2 * i, 2 * i + 3] += self.hbar_ev * v_3 * pi_half
            self._matrix[2 * i + 3, 2 * i] += self.hbar_ev * v_3 * pi_half.conjugate()
            if i < self.n - 1:
                pi_half = self._get_pi(self.q, self.mag, i + 0.5, mag_dep=self.mag_dep)
                self._matrix[2 * i + 1, 2 * (i + 1) + 1] += (
                    -self.hbar_ev * v_4 * pi_half.conjugate()
                )
                self._matrix[2 * (i + 1) + 1, 2 * i + 1] += (
                    -self.hbar_ev * v_4 * pi_half
                )
        except IndexError:
            pass

    def add_intralayer_term(
        self, i: int, term: complex, conjugate: bool = True
    ) -> None:
        """
        Add an intralayer term to the Hamiltonian matrix for layer i.

        The term is added to the B_i A_i element and its conjugate to the
        A_i B_i element, so passing hbar * v_F * pi gives the block
        [[0, hbar v_F pi^dagger], [hbar v_F pi, 0]].
        Args:
            i (int): The layer index.
            term (complex): The term to be added to the Hamiltonian matrix.
            conjugate (bool): If True, the A_i B_i element gets the complex
            conjugate of term. If False, both elements get term unchanged.
        """
        if i < 0 or i >= self.n:
            raise ValueError(
                f"Layer index out of bounds for intralayer term:\
                             \n{i} not in [0, {self.n - 1}]"
            )
        upper_term = np.conjugate(term) if conjugate else term
        self._matrix[2 * i, 2 * i + 1] += upper_term
        self._matrix[2 * i + 1, 2 * i] += term

    def add_interlayer_term(self, i: int, term: float) -> None:
        """
        Add an interlayer term to the Hamiltonian matrix between layers i and i+1.
        Args:
            i (int): The layer index.
            term (float): The term to be added to the Hamiltonian matrix.
        """
        if i < 0 or i >= self.n - 1:
            raise ValueError(
                f"Layer index out of bounds for interlayer term:\
                             \n{i} not in [0, {self.n - 2}]"
            )
        self._matrix[2 * i + 1, 2 * (i + 1)] += term
        self._matrix[2 * (i + 1), 2 * i + 1] += term

    def add_onsite_term(self, i: int, term: float, staggered: bool) -> None:
        """
        Add an onsite term to the Hamiltonian matrix for layer i.
        Args:
            i (int): The layer index.
            term (float): The term to be added to the Hamiltonian matrix.
            staggered (bool): If True, the term is added with opposite signs to the two
            sublattices of the layer. If False, the term is added with the same sign.
        """
        opposite_sign = -1 if staggered else 1
        self._matrix[2 * i, 2 * i] += term
        self._matrix[2 * i + 1, 2 * i + 1] += opposite_sign * term

    def construct_bf(self) -> None:
        """
        Constructs a Hamiltonian matrix with a Bernal fault between layers i and i+1.
        Args:
            i (int): The layer index where the fault is introduced.
        Returns:
            np.ndarray: The Hamiltonian matrix with the Bernal fault.
        """
        i = self.bernal_layer
        if i < 0 or i >= self.n - 1:
            raise ValueError(
                f"Layer index out of bounds for Bernal fault:\
                             \n{i} not in [0, {self.n - 2}]"
            )

        # get existing interlayer hopping between layers i and i+1
        # this accounts for any disorder that may have been added to the hopping terms
        hop1 = self._matrix[2 * i + 1, 2 * (i + 1)]
        hop2 = self._matrix[2 * (i + 1), 2 * i + 1]

        # Remove interlayer hopping between specified layers
        self._matrix[2 * i + 1, 2 * (i + 1)] = 0
        self._matrix[2 * (i + 1), 2 * i + 1] = 0

        # Add hopping between the other sublattices of the two layers
        self._matrix[2 * i, 2 * (i + 1) + 1] = hop1
        self._matrix[2 * (i + 1) + 1, 2 * i] = hop2

    def matrix(self) -> np.ndarray:
        return self._matrix

    def update_q(self, q: np.ndarray) -> np.ndarray:
        """
        Update the momentum vector and reconstruct the Hamiltonian matrix.
        Args:
            q (np.ndarray): A 2D momentum vector.
        Returns:
            np.ndarray: The updated Hamiltonian matrix.
        """
        self.q = q
        return self._construct_matrix()

    def update_mag(self, mag: np.ndarray) -> np.ndarray:
        """
        Update the magnetic field vector and reconstruct the Hamiltonian matrix.
        Args:
            mag (np.ndarray): A 2D magnetic field vector.
        Returns:
            np.ndarray: The updated Hamiltonian matrix.
        """
        self.mag = mag
        return self._construct_matrix()

    def update_fault(self, layer: int | None) -> np.ndarray:
        """
        Move the Bernal stacking fault to between layers `layer` and
        `layer + 1`, or remove it with None, and reconstruct the matrix.
        Any disorder already drawn is kept.
        Returns:
            np.ndarray: The updated Hamiltonian matrix.
        """
        self.bernal_fault = layer is not None
        if layer is not None:
            self.bernal_layer = layer
        return self._construct_matrix()

    def update_disorder(
        self,
        disorder_type: DisorderType | None = None,
        disorder_strength: float | None = None,
    ) -> np.ndarray:
        """
        Randomly draw new disorder values for the onsite and hopping disorder arrays and reconstruct the Hamiltonian matrix.
        Returns:
            np.ndarray: The updated Hamiltonian matrix with shuffled disorder.
        """
        if disorder_type is not None:
            self.disorder_type = disorder_type
        if disorder_strength is not None:
            self.disorder_strength = disorder_strength

        self.onsite_disorder_array = np.random.uniform(
            -self.disorder_strength, self.disorder_strength, size=self.n
        )
        self.hopping_disorder_array = np.random.uniform(
            -self.disorder_strength, self.disorder_strength, size=self.n - 1
        )
        return self._construct_matrix()
