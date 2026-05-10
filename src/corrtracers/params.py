"""
Cosmological parameter dataclasses for type-safe parameter handling.

This module provides a single-source-of-truth for cosmological parameters,
with methods for serialization and backend-specific conversion.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Generator, Literal, Self

import numpy as np

from corrtracers.config import CosmologySettings


def unbounded_tuple() -> tuple[float, float]:
    """Return a tuple representing unbounded parameter limits."""
    return (-np.inf, np.inf)


ParameterType = Literal["cosmology", "bias", "fnl"]


@dataclass(eq=False)
class Parameter:
    name: str
    value: float
    parameter_type: ParameterType
    latex_label: str
    bounds: tuple[float, float] = field(default_factory=unbounded_tuple)
    is_active: bool = field(default=False)
    finite_differencing_step: float = 1e-3
    finite_differencing_is_relative: bool = True

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Parameter):
            return self.name == other.name
        return NotImplemented

    def is_compatible_with(self, other: "Parameter") -> bool:
        """Return whether two parameters can be treated as the same model degree of freedom.

        Compatibility is stricter than ``__eq__`` (which is intentionally name-based)
        and is used when the same name appears in multiple kernels/observables.
        """
        return (
            self.name == other.name
            and self.parameter_type == other.parameter_type
            and self.bounds == other.bounds
            and self.finite_differencing_step == other.finite_differencing_step
            and self.finite_differencing_is_relative
            == other.finite_differencing_is_relative
        )

    @property
    def is_fnl(self) -> bool:
        return self.parameter_type == "fnl"

    @property
    def is_cosmological_parameter(self) -> bool:
        return self.parameter_type == "cosmology"

    @property
    def is_bias_parameter(self) -> bool:
        return self.parameter_type == "bias"

    def escaped_latex_label(self) -> str:
        """Return a LaTeX label with special characters escaped for matplotlib."""
        _label_stripped = self.latex_label.lstrip("$").rstrip("$")
        return rf"${_label_stripped}$"

    @contextmanager
    def with_value(self, value: float) -> Generator[Parameter, None, None]:
        """Temporarily set this parameter's value and restore it on exit."""
        original_value = self.value
        try:
            self.value = float(value)
            yield self
        finally:
            self.value = original_value

    @contextmanager
    def shift(
        self, direction: Literal["left", "right"]
    ) -> Generator[Parameter, None, None]:
        """Temporarily shift this parameter value left/right by its finite-difference step."""
        delta = self.finite_differencing_step
        if direction == "left":
            delta = -delta
        if self.finite_differencing_is_relative:
            new_value = self.value * (1 + delta)
        else:
            new_value = self.value + delta
        new_value = np.clip(new_value, self.bounds[0], self.bounds[1]).item()
        with self.with_value(new_value) as shifted:
            yield shifted

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize all dataclass fields.

        Uses :func:`dataclasses.asdict`, so the result matches the constructor
        fields consumed by :meth:`from_dict` (symmetric round-trip in Python).
        For strict JSON, note that ``bounds`` may contain non-finite floats
        (``json`` encodes those as ``Infinity`` unless you use a custom codec).
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """
        Create Parameter from a dictionary.

        Parameters
        ----------
        d : dict
            Dictionary with parameter attributes.

        Returns
        -------
        Parameter
            New Parameter instance.
        """
        bounds_raw = d.get("bounds", unbounded_tuple())
        bounds = (
            tuple(bounds_raw)
            if isinstance(bounds_raw, (list, tuple))
            else unbounded_tuple()
        )
        return cls(
            name=d["name"],
            value=d["value"],
            parameter_type=d["parameter_type"],
            latex_label=d["latex_label"],
            bounds=bounds,
            is_active=d.get("is_active", False),
            finite_differencing_step=d.get("finite_differencing_step", 1e-3),
            finite_differencing_is_relative=d.get(
                "finite_differencing_is_relative", True
            ),
        )


@dataclass
class CosmologyParams:
    h: Parameter
    Omega_b: Parameter
    Omega_c: Parameter
    A_s: Parameter
    n_s: Parameter
    Neff: Parameter
    m_nu: Parameter
    Omega_k: Parameter
    w0: Parameter
    wa: Parameter

    @classmethod
    def param_names(cls) -> list[str]:
        """Dynamically get parameter names from fields."""
        return [f.name for f in fields(cls)]

    @property
    def H0(self) -> float:
        return 100.0 * self.h.value

    @property
    def Omega_b_h2(self) -> float:
        return self.Omega_b.value * self.h.value**2

    @property
    def Omega_c_h2(self) -> float:
        return self.Omega_c.value * self.h.value**2

    @property
    def Omega_m(self) -> float:
        return self.Omega_b.value + self.Omega_c.value

    @property
    def Omega_m_h2(self) -> float:
        return self.Omega_m * self.h.value**2

    @classmethod
    def from_values(
        cls,
        h: float,
        Omega_b: float,
        Omega_c: float,
        A_s: float,
        n_s: float,
        Neff: float = 3.046,
        m_nu: float = 0.0,
        Omega_k: float = 0.0,
        w0: float = -1.0,
        wa: float = 0.0,
    ) -> Self:
        return cls(
            h=Parameter(
                name="h",
                value=h,
                parameter_type="cosmology",
                latex_label="h",
                bounds=(0.4, 1.0),
            ),
            Omega_b=Parameter(
                name="Omega_b",
                value=Omega_b,
                parameter_type="cosmology",
                latex_label="\\Omega_b",
                bounds=(0.0, 1.0),
            ),
            Omega_c=Parameter(
                name="Omega_c",
                value=Omega_c,
                parameter_type="cosmology",
                latex_label="\\Omega_c",
                bounds=(0.0, 1.0),
            ),
            A_s=Parameter(
                name="A_s",
                value=A_s,
                parameter_type="cosmology",
                latex_label="A_s",
                bounds=(1e-10, 1e-8),
            ),
            n_s=Parameter(
                name="n_s",
                value=n_s,
                parameter_type="cosmology",
                latex_label="n_s",
                bounds=(0.8, 1.2),
            ),
            Neff=Parameter(
                name="Neff",
                value=Neff,
                parameter_type="cosmology",
                latex_label="N_\\mathrm{eff}",
            ),
            m_nu=Parameter(
                name="m_nu",
                value=m_nu,
                parameter_type="cosmology",
                latex_label="\\sum m_{\\nu}",
                bounds=(0.0, np.inf),
            ),
            Omega_k=Parameter(
                name="Omega_k",
                value=Omega_k,
                parameter_type="cosmology",
                latex_label="\\Omega_k",
            ),
            w0=Parameter(
                name="w0", value=w0, parameter_type="cosmology", latex_label="w_0"
            ),
            wa=Parameter(
                name="wa", value=wa, parameter_type="cosmology", latex_label="w_a"
            ),
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CosmologyParams":
        if "h" not in d:
            raise ValueError("Missing required parameter: h")

        h = d["h"]

        if "Omega_b" in d:
            Omega_b = d["Omega_b"]
        elif "Omega_b_h2" in d:
            Omega_b = d["Omega_b_h2"] / h**2
        else:
            raise ValueError("Must provide either Omega_b or Omega_b_h2")

        if "Omega_c" in d:
            Omega_c = d["Omega_c"]
        elif "Omega_c_h2" in d:
            Omega_c = d["Omega_c_h2"] / h**2
        else:
            raise ValueError("Must provide either Omega_c or Omega_c_h2")

        if "A_s" not in d:
            raise ValueError("Missing required parameter: A_s")
        if "n_s" not in d:
            raise ValueError("Missing required parameter: n_s")

        return cls.from_values(
            h=h,
            Omega_b=Omega_b,
            Omega_c=Omega_c,
            A_s=d["A_s"],
            n_s=d["n_s"],
            Neff=d.get("Neff", d.get("N_eff", 3.046)),
            m_nu=d.get("m_nu", 0.0),
            Omega_k=d.get("Omega_k", 0.0),
            w0=d.get("w0", -1.0),
            wa=d.get("wa", 0.0),
        )

    @classmethod
    def from_settings(cls, settings: CosmologySettings) -> "CosmologyParams":
        """Create CosmologyParams from a CosmologySettings pydantic model."""
        d = settings.model_dump(exclude={"camb", "class_settings"})
        params = {k: v for k, v in d.items() if isinstance(v, (int, float))}
        return cls.from_dict(params)

    def to_dict(self) -> dict[str, Any]:
        return {
            "h": self.h.value,
            "Omega_b": self.Omega_b.value,
            "Omega_c": self.Omega_c.value,
            "A_s": self.A_s.value,
            "n_s": self.n_s.value,
            "Neff": self.Neff.value,
            "m_nu": self.m_nu.value,
            "Omega_k": self.Omega_k.value,
            "w0": self.w0.value,
            "wa": self.wa.value,
        }

    def to_camb_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "H0": self.H0,
            "ombh2": self.Omega_b_h2,
            "omch2": self.Omega_c_h2,
            "omk": self.Omega_k.value,
            "ns": self.n_s.value,
            "As": self.A_s.value,
            "nnu": self.Neff.value,
            "mnu": self.m_nu.value,
        }
        if self.w0.value != -1.0 or self.wa.value != 0.0:
            params["w"] = self.w0.value
            params["wa"] = self.wa.value
        return params

    def to_class_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "h": self.h.value,
            "omega_b": self.Omega_b_h2,
            "omega_cdm": self.Omega_c_h2,
            "Omega_k": self.Omega_k.value,
            "n_s": self.n_s.value,
            "A_s": self.A_s.value,
            "N_eff": self.Neff.value,
        }
        if self.m_nu.value > 0:
            params["m_ncdm"] = self.m_nu.value
        if self.w0.value != -1.0 or self.wa.value != 0.0:
            params["Omega_Lambda"] = 0
            params["w0_fld"] = self.w0.value
            params["wa_fld"] = self.wa.value
        return params

    def with_perturbed_parameter(
        self,
        param_name: str,
        delta: float = 1e-3,
        relative: bool = True,
    ) -> "CosmologyParams":
        """
        Return new CosmologyParams with one parameter shifted.

        Parameters
        ----------
        param_name : str
            Name of parameter to perturb (e.g., "h", "Omega_b", "Omega_c")
        delta : float
            Perturbation amount
        relative : bool
            If True, delta is fractional; if False, absolute

        Returns
        -------
        CosmologyParams
            New instance with perturbed parameter

        Raises
        ------
        AttributeError
            If param_name is not a valid cosmology parameter
        TypeError
            If the parameter is not a Parameter instance
        """
        if param_name not in self.param_names():
            raise AttributeError(
                f"Unknown cosmology parameter: '{param_name}'. "
                f"Valid parameters: {', '.join(self.param_names())}"
            )

        current_param = getattr(self, param_name)
        if not isinstance(current_param, Parameter):
            raise TypeError(
                f"'{param_name}' is not a Parameter instance (got {type(current_param).__name__}). "
                f"Use one of: {', '.join(self.param_names())}"
            )
        if relative:
            shifted_value = current_param.value * (1 + delta)
        else:
            shifted_value = current_param.value + delta
        shifted_value = float(
            np.clip(shifted_value, current_param.bounds[0], current_param.bounds[1])
        )
        shifted_param = Parameter(
            name=current_param.name,
            value=shifted_value,
            parameter_type=current_param.parameter_type,
            latex_label=current_param.latex_label,
            bounds=current_param.bounds,
            is_active=current_param.is_active,
            finite_differencing_step=current_param.finite_differencing_step,
            finite_differencing_is_relative=current_param.finite_differencing_is_relative,
        )

        # Build kwargs for all parameters
        kwargs = {}
        for name in self.param_names():
            if name == param_name:
                kwargs[name] = shifted_param
            else:
                kwargs[name] = getattr(self, name)

        return CosmologyParams(**kwargs)


@dataclass
class ParameterList:
    cosmology_params: CosmologyParams
    tracer_params: list[Parameter] = field(default_factory=list)

    def active_params(self) -> list[Parameter]:
        active = [
            getattr(self.cosmology_params, name)
            for name in CosmologyParams.param_names()
            if getattr(self.cosmology_params, name).is_active
        ]
        active.extend([p for p in self.tracer_params if p.is_active])
        return active

    def all_params(self) -> list[Parameter]:
        params = [
            getattr(self.cosmology_params, name)
            for name in CosmologyParams.param_names()
        ]
        params.extend(self.tracer_params)
        return params

    def get_parameter(self, name: str) -> Parameter:
        if name in CosmologyParams.param_names():
            return getattr(self.cosmology_params, name)
        for param in self.tracer_params:
            if param.name == name:
                return param
        raise ValueError(f"Unknown parameter: {name}")

    def with_active(self, names: list[str]) -> "ParameterList":
        """
        Return a copy with specified parameters marked as active.

        This is a functional approach that does not mutate the original.

        Parameters
        ----------
        names : list[str]
            Parameter names to mark as active

        Returns
        -------
        ParameterList
            New instance with specified parameters active

        Raises
        ------
        ValueError
            If any name is not a valid parameter
        """
        # Validate all names first
        valid_names = set(CosmologyParams.param_names()) | {
            p.name for p in self.tracer_params
        }
        invalid = set(names) - valid_names
        if invalid:
            raise ValueError(
                f"Unknown parameters: {sorted(invalid)}. "
                f"Valid parameters: {sorted(valid_names)}"
            )

        names_set = set(names)

        # Create new cosmology params with updated is_active flags
        new_cosmo_kwargs = {}
        for param_name in CosmologyParams.param_names():
            old_param = getattr(self.cosmology_params, param_name)
            new_cosmo_kwargs[param_name] = Parameter(
                name=old_param.name,
                value=old_param.value,
                parameter_type=old_param.parameter_type,
                latex_label=old_param.latex_label,
                bounds=old_param.bounds,
                is_active=param_name in names_set,
            )
        new_cosmology = CosmologyParams(**new_cosmo_kwargs)

        # Create new tracer params with updated is_active flags
        new_tracer_params = [
            Parameter(
                name=p.name,
                value=p.value,
                parameter_type=p.parameter_type,
                latex_label=p.latex_label,
                bounds=p.bounds,
                is_active=p.name in names_set,
            )
            for p in self.tracer_params
        ]

        return ParameterList(
            cosmology_params=new_cosmology,
            tracer_params=new_tracer_params,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cosmology": self.cosmology_params.to_dict(),
            "tracers": [p.to_dict() for p in self.tracer_params],
        }
