import logging

import pyccl as ccl

from .utils import get_required, get_either

logger = logging.getLogger(__name__)


def get_cosmology(**kwargs) -> ccl.Cosmology:
    h = get_required(kwargs, "h")
    key, value = get_either(kwargs, "Omega_c", "Omega_c_h2")
    Omega_c = value if key == "Omega_c" else value / h**2
    key, value = get_either(kwargs, "Omega_b", "Omega_b_h2")
    Omega_b = value if key == "Omega_b" else value / h**2
    n_s = get_required(kwargs, "n_s")
    Neff = get_required(kwargs, "Neff")
    key, value = get_either(kwargs, "A_s", "sigma8")
    A_s = value if key == "A_s" else None
    sigma8 = value if key == "sigma8" else None
    Omega_k = kwargs.get("Omega_k", 0)
    w0 = kwargs.get("w0", -1)
    wa = kwargs.get("wa", 0)
    m_nu = kwargs.get("m_nu", 0)
    transfer_function = get_required(kwargs, "transfer_function")
    matter_power_spectrum = get_required(kwargs, "matter_power_spectrum")
    attrs = {
        "h": h,
        "Omega_b": Omega_b,
        "Omega_c": Omega_c,
        "Omega_k": Omega_k,
        "w0": w0,
        "wa": wa,
        "n_s": n_s,
        "A_s": A_s,
        "sigma8": sigma8,
        "Neff": Neff,
        "m_nu": m_nu,
        "transfer_function": transfer_function,
        "matter_power_spectrum": matter_power_spectrum,
    }
    logger.info("Setting Cosmology instance with parameters:")
    for k, v in attrs.items():
        logger.info("%s: %s", k, v)

    return ccl.Cosmology(**attrs)
