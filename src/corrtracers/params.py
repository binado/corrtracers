"""
Cosmological parameter dataclasses for type-safe parameter handling.

This module provides a single-source-of-truth for cosmological parameters,
with methods for serialization and backend-specific conversion.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from corrtracers.config import Config


@dataclass
class CosmologyParams:
    """
    Single-source-of-truth for cosmological parameters.

    Uses fractional densities (Omega_X) as primary representation.
    Physical densities (Omega_X_h2) are computed properties.

    Parameters
    ----------
    h : float
        Dimensionless Hubble parameter (H0 / 100 km/s/Mpc).
    Omega_b : float
        Baryon density parameter at z=0.
    Omega_c : float
        Cold dark matter density parameter at z=0.
    A_s : float
        Primordial scalar amplitude (at pivot scale k=0.05/Mpc).
    n_s : float
        Scalar spectral index.
    N_eff : float, optional
        Effective number of relativistic species (default: 3.046).
    m_nu : float, optional
        Sum of neutrino masses in eV (default: 0.0).
    Omega_k : float, optional
        Curvature density parameter (default: 0.0, flat universe).
    w0 : float, optional
        Dark energy equation of state w(a) = w0 + wa*(1-a) (default: -1.0).
    wa : float, optional
        Dark energy equation of state evolution (default: 0.0).

    Examples
    --------
    >>> params = CosmologyParams(h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96)
    >>> params.H0
    70.0
    >>> params.Omega_m
    0.3
    >>> params.Omega_b_h2
    0.0245
    """

    # Primary parameters (fractional densities)
    h: float
    Omega_b: float
    Omega_c: float
    A_s: float
    n_s: float

    # Optional parameters with sensible defaults
    N_eff: float = 3.046
    m_nu: float = 0.0
    Omega_k: float = 0.0
    w0: float = -1.0
    wa: float = 0.0

    # --- Computed Properties (Physical Densities) ---

    @property
    def H0(self) -> float:
        """Hubble constant in km/s/Mpc."""
        return 100.0 * self.h

    @property
    def Omega_b_h2(self) -> float:
        """Physical baryon density."""
        return self.Omega_b * self.h**2

    @property
    def Omega_c_h2(self) -> float:
        """Physical CDM density."""
        return self.Omega_c * self.h**2

    @property
    def Omega_m(self) -> float:
        """Total matter density (Omega_b + Omega_c)."""
        return self.Omega_b + self.Omega_c

    @property
    def Omega_m_h2(self) -> float:
        """Physical total matter density."""
        return self.Omega_m * self.h**2

    # --- Factory Methods ---

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CosmologyParams:
        """
        Create CosmologyParams from a dictionary.

        Handles both fractional densities (Omega_X) and physical densities
        (Omega_X_h2) formats, converting as needed.

        Parameters
        ----------
        d : dict
            Dictionary containing cosmological parameters. Must include 'h'
            and either 'Omega_b'/'Omega_c' or 'Omega_b_h2'/'Omega_c_h2'.

        Returns
        -------
        CosmologyParams
            New instance with parsed parameters.

        Raises
        ------
        ValueError
            If required parameters are missing.
        """
        if "h" not in d:
            raise ValueError("Missing required parameter: h")

        h = d["h"]

        # Handle Omega_b or Omega_b_h2
        if "Omega_b" in d:
            Omega_b = d["Omega_b"]
        elif "Omega_b_h2" in d:
            Omega_b = d["Omega_b_h2"] / h**2
        else:
            raise ValueError("Must provide either Omega_b or Omega_b_h2")

        # Handle Omega_c or Omega_c_h2
        if "Omega_c" in d:
            Omega_c = d["Omega_c"]
        elif "Omega_c_h2" in d:
            Omega_c = d["Omega_c_h2"] / h**2
        else:
            raise ValueError("Must provide either Omega_c or Omega_c_h2")

        # Required primordial parameters
        if "A_s" not in d:
            raise ValueError("Missing required parameter: A_s")
        if "n_s" not in d:
            raise ValueError("Missing required parameter: n_s")

        return cls(
            h=h,
            Omega_b=Omega_b,
            Omega_c=Omega_c,
            A_s=d["A_s"],
            n_s=d["n_s"],
            # Handle both N_eff and Neff spellings
            N_eff=d.get("N_eff", d.get("Neff", 3.046)),
            m_nu=d.get("m_nu", 0.0),
            Omega_k=d.get("Omega_k", 0.0),
            w0=d.get("w0", -1.0),
            wa=d.get("wa", 0.0),
        )

    @classmethod
    def from_config(cls, config: Config) -> CosmologyParams:
        """
        Create CosmologyParams from a Config object.

        Extracts parameters from the [cosmology] section of the configuration.

        Parameters
        ----------
        config : Config
            Configuration object with cosmology parameters.

        Returns
        -------
        CosmologyParams
            New instance with parameters from config.
        """
        cosmology_dict = config.get("cosmology", {})
        # Filter to numeric values only (exclude nested sections like [cosmology.camb])
        params = {
            k: v for k, v in cosmology_dict.items() if isinstance(v, (int, float))
        }
        return cls.from_dict(params)

    # --- Serialization ---

    def to_dict(self) -> dict[str, Any]:
        """
        Convert to dictionary containing primary parameters.

        Returns
        -------
        dict
            Dictionary with all dataclass fields (primary parameters only,
            not computed properties).
        """
        return asdict(self)

    # --- Backend Conversion ---

    def to_camb_params(self) -> dict[str, Any]:
        """
        Convert to CAMB parameter dictionary.

        Returns
        -------
        dict
            Dictionary with CAMB-formatted cosmological parameters.
            Keys: H0, ombh2, omch2, omk, ns, As, nnu, mnu.

        Notes
        -----
        Dark energy parameters (w0, wa) are included if non-standard.
        CAMB handles these via the DarkEnergy module.
        """
        params: dict[str, Any] = {
            "H0": self.H0,
            "ombh2": self.Omega_b_h2,
            "omch2": self.Omega_c_h2,
            "omk": self.Omega_k,
            "ns": self.n_s,
            "As": self.A_s,
            "nnu": self.N_eff,
            "mnu": self.m_nu,
        }
        # Include dark energy parameters if non-standard
        if self.w0 != -1.0 or self.wa != 0.0:
            params["w"] = self.w0
            params["wa"] = self.wa
        return params

    def to_class_params(self) -> dict[str, Any]:
        """
        Convert to CLASS parameter dictionary.

        Returns
        -------
        dict
            Dictionary with CLASS-formatted cosmological parameters.
            Keys: h, omega_b, omega_cdm, Omega_k, n_s, A_s, N_eff.

        Notes
        -----
        Neutrino mass (m_ncdm) is only included if m_nu > 0.
        Dark energy parameters are included if non-standard.
        """
        params: dict[str, Any] = {
            "h": self.h,
            "omega_b": self.Omega_b_h2,
            "omega_cdm": self.Omega_c_h2,
            "Omega_k": self.Omega_k,
            "n_s": self.n_s,
            "A_s": self.A_s,
            "N_eff": self.N_eff,
        }
        if self.m_nu > 0:
            params["m_ncdm"] = self.m_nu
        if self.w0 != -1.0 or self.wa != 0.0:
            # CLASS uses fluid dark energy model
            params["Omega_Lambda"] = 0  # Let CLASS compute from closure
            params["w0_fld"] = self.w0
            params["wa_fld"] = self.wa
        return params

    # --- Fisher Matrix Support ---

    def perturb(
        self, param_name: str, delta: float, relative: bool = False
    ) -> CosmologyParams:
        """
        Return new CosmologyParams with one parameter perturbed.

        Parameters
        ----------
        param_name : str
            Name of parameter to perturb (e.g., "h", "Omega_b", "n_s").
        delta : float
            Perturbation amount (absolute or relative).
        relative : bool, optional
            If True, delta is interpreted as fractional (param *= 1 + delta).
            If False, delta is added directly (param += delta).
            Default is False.

        Returns
        -------
        CosmologyParams
            New instance with perturbed parameter. The original instance
            is unchanged.

        Raises
        ------
        ValueError
            If param_name is not a valid parameter name.

        Examples
        --------
        >>> params = CosmologyParams(h=0.7, Omega_b=0.05, Omega_c=0.25,
        ...                          A_s=2e-9, n_s=0.96)
        >>> perturbed = params.perturb("h", 0.01)
        >>> perturbed.h
        0.71
        >>> params.h  # Original unchanged
        0.7

        >>> perturbed_rel = params.perturb("h", 0.01, relative=True)
        >>> perturbed_rel.h
        0.707
        """
        valid_names = self.parameter_names()
        if param_name not in valid_names:
            raise ValueError(
                f"Unknown parameter: {param_name}. Valid names: {valid_names}"
            )

        current_value = getattr(self, param_name)
        if relative:
            new_value = current_value * (1 + delta)
        else:
            new_value = current_value + delta

        # Create a copy with the updated parameter
        new_params = copy.copy(self)
        object.__setattr__(new_params, param_name, new_value)
        return new_params

    def parameter_names(self) -> list[str]:
        """
        Return list of parameter names that can be perturbed.

        Returns
        -------
        list of str
            Names of all primary parameters in this dataclass.
        """
        return [f.name for f in fields(self)]
