import numpy as np
import numpy.typing as npt


def compute_auto_covariance(
    ells: npt.NDArray,
    cl: npt.NDArray,
    noise: npt.NDArray,
    f_sky: float = 1,
) -> npt.NDArray:
    """Compute the Gaussian covariance for an auto-power spectrum.

    See Eq. (3.22) of https://arxiv.org/pdf/2301.08381.

    Parameters
    ----------
    ells : npt.NDArray
        Array of multipole moments.
    cl : npt.NDArray
        Array of power spectrum values.
    noise : npt.NDArray
        Array of noise power spectrum values.
    f_sky : float, optional
        Fraction of the sky observed, by default 1.

    Returns
    -------
    npt.NDArray
        Covariance array (diagonal elements of the covariance matrix).
    """
    pref = 2 / ((2 * ells + 1) * f_sky)
    cov = pref * (cl + noise) ** 2
    return cov


def compute_cross_covariance(
    ells: npt.NDArray,
    cl_1: npt.NDArray,
    cl_2: npt.NDArray,
    cl_12: npt.NDArray,
    noise_1: npt.NDArray | None = None,
    noise_2: npt.NDArray | None = None,
    noise_12: npt.NDArray | None = None,
    f_sky: float = 1,
) -> npt.NDArray:
    """Compute the Gaussian covariance for a cross-power spectrum.

    Parameters
    ----------
    ells : npt.NDArray
        Array of multipole moments.
    cl_1 : npt.NDArray
        Auto-power spectrum of tracer 1.
    cl_2 : npt.NDArray
        Auto-power spectrum of tracer 2.
    cl_12 : npt.NDArray
        Cross-power spectrum between tracers 1 and 2.
    noise_1 : npt.NDArray, optional
        Noise power spectrum for tracer 1.
    noise_2 : npt.NDArray, optional
        Noise power spectrum for tracer 2.
    noise_12 : npt.NDArray, optional
        Cross-noise power spectrum (usually zero).
    f_sky : float, optional
        Fraction of the sky observed, by default 1.

    Returns
    -------
    npt.NDArray
        Covariance array (diagonal elements of the covariance matrix).
    """
    pref = 2 / ((2 * ells + 1) * f_sky)
    if noise_1 is None:
        noise_1 = np.zeros_like(cl_1)
    if noise_2 is None:
        noise_2 = np.zeros_like(cl_2)
    if noise_12 is None:
        noise_12 = np.zeros_like(cl_12)

    cov = pref * ((cl_1 + noise_1) * (cl_2 + noise_2) + (cl_12 + noise_12) ** 2)
    return cov
