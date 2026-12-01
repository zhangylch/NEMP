import numpy as np
import functools
import math


def contract_sph(rmaxl, prmaxl, dtype=None):
    """Prepare the sparse CG indices used by params and saved in ModelConfig."""
    import jax.numpy as jnp

    if not 1 <= prmaxl <= rmaxl:
        raise ValueError("Expected 1 <= prmaxl <= rmaxl.")
    index_i1, index_i2, cg_array = [], [], []
    index_den, index_add, index_squ = [], [], []
    count_l = np.zeros(prmaxl)
    num_cg, num_den = 0, 0
    for lf in range(prmaxl):
        for li1 in range(rmaxl):
            low = abs(li1 - lf)
            up = min(prmaxl, li1 + lf + 1)
            for li2 in range(low, up):
                if (li1 + li2 + lf) % 2 != 0:
                    continue
                cg = clebsch_gordan(li1, li2, lf)
                count_l[lf] += 1
                for mf in range(2 * lf + 1):
                    index_squ.append(num_cg)
                    for mi1 in range(2 * li1 + 1):
                        for mi2 in range(2 * li2 + 1):
                            if abs(cg[mi1, mi2, mf]) > 1e-12:
                                index_i1.append(li1 * li1 + mi1)
                                index_i2.append(li2 * li2 + mi2)
                                cg_array.append(cg[mi1, mi2, mf])
                                index_den.append(num_den)
                                index_add.append(lf * lf + mf)
                    num_den += 1
                num_cg += 1

    index_l = np.repeat(np.arange(rmaxl), 2 * np.arange(rmaxl) + 1)
    return dict(
        index_i1=jnp.asarray(index_i1, dtype=jnp.int32),
        index_i2=jnp.asarray(index_i2, dtype=jnp.int32),
        ens_cg=jnp.asarray(cg_array, dtype=dtype),
        index_den=jnp.asarray(index_den, dtype=jnp.int32),
        index_add=jnp.asarray(index_add, dtype=jnp.int32),
        index_squ=jnp.asarray(index_squ, dtype=jnp.int32),
        index_l=jnp.asarray(index_l, dtype=jnp.int32),
        count_l=jnp.asarray(count_l, dtype=dtype),
        num_cg=num_cg,
    )

# copy form e3nn https://github.com/e3nn/e3nn-jax/blob/main/e3nn_jax/_src  to get the cg coeffcients for real speherical harmonic expansion

def _su2_cg(idx1, idx2, idx3):
    """Calculates the Clebsch-Gordon coefficient.

    Copied from the ``clebsch`` function in ``qutip``.
    """
    from fractions import Fraction

    j1, m1 = idx1
    j2, m2 = idx2

    j3, m3 = idx3

    if m3 != m1 + m2:
        return 0
    vmin = int(max([-j1 + j2 + m3, -j1 + m1, 0]))
    vmax = int(min([j2 + j3 + m1, j3 - j1 + j2, j3 + m3]))

    def f(n):
        assert n == round(n)
        return math.factorial(round(n))

    C = (
        (2.0 * j3 + 1.0)
        * Fraction(
            f(j3 + j1 - j2)
            * f(j3 - j1 + j2)
            * f(j1 + j2 - j3)
            * f(j3 + m3)
            * f(j3 - m3),
            f(j1 + j2 + j3 + 1) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2),
        )
    ) ** 0.5

    S = 0
    for v in range(vmin, vmax + 1):
        S += (-1.0) ** (v + j2 + m2) * Fraction(
            f(j2 + j3 + m1 - v) * f(j1 - m1 + v),
            f(v) * f(j3 - j1 + j2 - v) * f(j3 + m3 - v) * f(v + j1 - j2 - m3),
        )
    C = C * S
    return C


def su2_clebsch_gordan(j1: float, j2: float, j3: float) -> np.ndarray:
    """Calculates the Clebsch-Gordon matrix."""
    assert isinstance(j1, (int, float))
    assert isinstance(j2, (int, float))
    assert isinstance(j3, (int, float))
    mat = np.zeros((int(2 * j1 + 1), int(2 * j2 + 1), int(2 * j3 + 1)))
    if int(2 * j3) in range(int(2 * abs(j1 - j2)), int(2 * (j1 + j2)) + 1, 2):
        for m1 in (x / 2 for x in range(-int(2 * j1), int(2 * j1) + 1, 2)):
            for m2 in (x / 2 for x in range(-int(2 * j2), int(2 * j2) + 1, 2)):
                if abs(m1 + m2) <= j3:
                    mat[int(j1 + m1), int(j2 + m2), int(j3 + m1 + m2)] = _su2_cg(
                        (j1, m1), (j2, m2), (j3, m1 + m2)
                    )
    return mat / math.sqrt(2 * j3 + 1)

def change_basis_real_to_complex(l: int) -> np.ndarray:
    # https://en.wikipedia.org/wiki/Spherical_harmonics#Real_form
    q = np.zeros((2 * l + 1, 2 * l + 1), dtype=np.complex128)
    for m in range(-l, 0):
        q[l + m, l + abs(m)] = 1 / np.sqrt(2)
        q[l + m, l - abs(m)] = -1j / np.sqrt(2)
    q[l, l] = 1
    for m in range(1, l + 1):
        q[l + m, l + abs(m)] = (-1) ** m / np.sqrt(2)
        q[l + m, l - abs(m)] = 1j * (-1) ** m / np.sqrt(2)

    # Added factor of 1j**l to make the Clebsch-Gordan coefficients real
    return (-1j) ** l * q


def clebsch_gordan(l1: int, l2: int, l3: int) -> np.ndarray:
    return _clebsch_gordan(l1, l2, l3).copy()


@functools.cache
def _clebsch_gordan(l1: int, l2: int, l3: int) -> np.ndarray:
    r"""The Clebsch-Gordan coefficients of the real irreducible representations of :math:`SO(3)`.

    Args:
        l1 (int): the representation order of the first irrep
        l2 (int): the representation order of the second irrep
        l3 (int): the representation order of the third irrep

    Returns:
        np.ndarray: the Clebsch-Gordan coefficients
    """
    C = su2_clebsch_gordan(l1, l2, l3)
    Q1 = change_basis_real_to_complex(l1)
    Q2 = change_basis_real_to_complex(l2)
    Q3 = change_basis_real_to_complex(l3)
    C = np.einsum("ij,kl,mn,ikn->jlm", Q1, Q2, np.conj(Q3.T), C)

    assert np.all(np.abs(np.imag(C)) < 1e-5)
    return np.real(C)

