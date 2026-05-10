"""Tests for the CosmologyParams dataclass."""

from dataclasses import asdict
from typing import Any

import pytest

from corrtracers.params import CosmologyParams, Parameter


class TestCosmologyParamsCreation:
    """Tests for CosmologyParams instantiation."""

    def test_basic_creation(self) -> None:
        """Test basic instantiation with required parameters."""
        params = CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96
        )
        assert params.h.value == 0.7
        assert params.Omega_b.value == 0.05
        assert params.Omega_c.value == 0.25
        assert params.A_s.value == 2e-9
        assert params.n_s.value == 0.96

    def test_default_values(self) -> None:
        """Test that optional parameters have correct defaults."""
        params = CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96
        )
        assert params.Neff.value == 3.046
        assert params.m_nu.value == 0.0
        assert params.Omega_k.value == 0.0
        assert params.w0.value == -1.0
        assert params.wa.value == 0.0

    def test_custom_optional_values(self) -> None:
        """Test instantiation with custom optional parameters."""
        params = CosmologyParams.from_values(
            h=0.7,
            Omega_b=0.05,
            Omega_c=0.25,
            A_s=2e-9,
            n_s=0.96,
            Neff=3.0,
            m_nu=0.06,
            Omega_k=0.01,
            w0=-0.9,
            wa=0.1,
        )
        assert params.Neff.value == 3.0
        assert params.m_nu.value == 0.06
        assert params.Omega_k.value == 0.01
        assert params.w0.value == -0.9
        assert params.wa.value == 0.1


class TestCosmologyParamsProperties:
    """Tests for computed properties."""

    @pytest.fixture
    def params(self) -> CosmologyParams:
        """Standard cosmology parameters fixture."""
        return CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96
        )

    def test_H0(self, params: CosmologyParams) -> None:
        """Test H0 property."""
        assert params.H0 == 70.0

    def test_Omega_b_h2(self, params: CosmologyParams) -> None:
        """Test physical baryon density property."""
        expected = 0.05 * 0.7**2
        assert pytest.approx(params.Omega_b_h2, rel=1e-10) == expected

    def test_Omega_c_h2(self, params: CosmologyParams) -> None:
        """Test physical CDM density property."""
        expected = 0.25 * 0.7**2
        assert pytest.approx(params.Omega_c_h2, rel=1e-10) == expected

    def test_Omega_m(self, params: CosmologyParams) -> None:
        """Test total matter density property."""
        assert pytest.approx(params.Omega_m, rel=1e-10) == 0.30

    def test_Omega_m_h2(self, params: CosmologyParams) -> None:
        """Test physical total matter density property."""
        expected = 0.30 * 0.7**2
        assert pytest.approx(params.Omega_m_h2, rel=1e-10) == expected


class TestCosmologyParamsFromDict:
    """Tests for from_dict factory method."""

    def test_from_dict_with_omega(self) -> None:
        """Test from_dict with fractional densities."""
        d: dict[str, Any] = {
            "h": 0.7,
            "Omega_b": 0.05,
            "Omega_c": 0.25,
            "A_s": 2e-9,
            "n_s": 0.96,
        }
        params = CosmologyParams.from_dict(d)
        assert params.Omega_b.value == 0.05
        assert params.Omega_c.value == 0.25

    def test_from_dict_with_omega_h2(self) -> None:
        """Test from_dict with physical densities."""
        d: dict[str, Any] = {
            "h": 0.7,
            "Omega_b_h2": 0.02352,
            "Omega_c_h2": 0.11662,
            "A_s": 2.145e-9,
            "n_s": 0.96,
        }
        params = CosmologyParams.from_dict(d)
        h = 0.7
        assert pytest.approx(params.Omega_b.value, rel=1e-6) == 0.02352 / h**2
        assert pytest.approx(params.Omega_c.value, rel=1e-6) == 0.11662 / h**2

    def test_from_dict_with_neff_spelling(self) -> None:
        """Test from_dict handles both N_eff and Neff spellings."""
        d1: dict[str, Any] = {
            "h": 0.7,
            "Omega_b": 0.05,
            "Omega_c": 0.25,
            "A_s": 2e-9,
            "n_s": 0.96,
            "N_eff": 3.0,
        }
        d2: dict[str, Any] = {
            "h": 0.7,
            "Omega_b": 0.05,
            "Omega_c": 0.25,
            "A_s": 2e-9,
            "n_s": 0.96,
            "Neff": 3.0,
        }
        params1 = CosmologyParams.from_dict(d1)
        params2 = CosmologyParams.from_dict(d2)
        assert params1.Neff.value == 3.0
        assert params2.Neff.value == 3.0

    def test_from_dict_missing_h(self) -> None:
        """Test that missing h raises error."""
        d: dict[str, Any] = {
            "Omega_b": 0.05,
            "Omega_c": 0.25,
            "A_s": 2e-9,
            "n_s": 0.96,
        }
        with pytest.raises(ValueError, match="Missing required parameter: h"):
            CosmologyParams.from_dict(d)

    def test_from_dict_missing_omega_b(self) -> None:
        """Test that missing baryon density raises error."""
        d: dict[str, Any] = {
            "h": 0.7,
            "Omega_c": 0.25,
            "A_s": 2e-9,
            "n_s": 0.96,
        }
        with pytest.raises(ValueError, match="Omega_b or Omega_b_h2"):
            CosmologyParams.from_dict(d)

    def test_from_dict_missing_omega_c(self) -> None:
        """Test that missing CDM density raises error."""
        d: dict[str, Any] = {
            "h": 0.7,
            "Omega_b": 0.05,
            "A_s": 2e-9,
            "n_s": 0.96,
        }
        with pytest.raises(ValueError, match="Omega_c or Omega_c_h2"):
            CosmologyParams.from_dict(d)

    def test_from_dict_missing_As(self) -> None:
        """Test that missing A_s raises error."""
        d: dict[str, Any] = {
            "h": 0.7,
            "Omega_b": 0.05,
            "Omega_c": 0.25,
            "n_s": 0.96,
        }
        with pytest.raises(ValueError, match="Missing required parameter: A_s"):
            CosmologyParams.from_dict(d)

    def test_from_dict_missing_ns(self) -> None:
        """Test that missing n_s raises error."""
        d: dict[str, Any] = {
            "h": 0.7,
            "Omega_b": 0.05,
            "Omega_c": 0.25,
            "A_s": 2e-9,
        }
        with pytest.raises(ValueError, match="Missing required parameter: n_s"):
            CosmologyParams.from_dict(d)

    def test_from_dict_with_optional_params(self) -> None:
        """Test from_dict with optional parameters."""
        d: dict[str, Any] = {
            "h": 0.7,
            "Omega_b": 0.05,
            "Omega_c": 0.25,
            "A_s": 2e-9,
            "n_s": 0.96,
            "m_nu": 0.06,
            "Omega_k": 0.01,
            "w0": -0.9,
            "wa": 0.1,
        }
        params = CosmologyParams.from_dict(d)
        assert params.m_nu.value == 0.06
        assert params.Omega_k.value == 0.01
        assert params.w0.value == -0.9
        assert params.wa.value == 0.1


class TestCosmologyParamsSerialization:
    """Tests for serialization methods."""

    @pytest.fixture
    def params(self) -> CosmologyParams:
        """Standard cosmology parameters fixture."""
        return CosmologyParams.from_values(
            h=0.7,
            Omega_b=0.05,
            Omega_c=0.25,
            A_s=2e-9,
            n_s=0.96,
            w0=-0.9,
            wa=0.1,
        )

    def test_to_dict(self, params: CosmologyParams) -> None:
        """Test to_dict returns all primary parameters."""
        d = params.to_dict()
        assert d["h"] == 0.7
        assert d["Omega_b"] == 0.05
        assert d["Omega_c"] == 0.25
        assert d["A_s"] == 2e-9
        assert d["n_s"] == 0.96
        assert d["w0"] == -0.9
        assert d["wa"] == 0.1

    def test_to_dict_roundtrip(self, params: CosmologyParams) -> None:
        """Test to_dict followed by from_dict preserves values."""
        d = params.to_dict()
        params2 = CosmologyParams.from_dict(d)
        assert params.h.value == params2.h.value
        assert params.Omega_b.value == params2.Omega_b.value
        assert params.Omega_c.value == params2.Omega_c.value
        assert params.A_s.value == params2.A_s.value
        assert params.n_s.value == params2.n_s.value
        assert params.Neff.value == params2.Neff.value
        assert params.m_nu.value == params2.m_nu.value
        assert params.Omega_k.value == params2.Omega_k.value
        assert params.w0.value == params2.w0.value
        assert params.wa.value == params2.wa.value


class TestParameterDictRoundtrip:
    """``Parameter.to_dict`` / ``from_dict`` symmetry."""

    def test_to_dict_matches_asdict_and_roundtrips(self) -> None:
        param = Parameter(
            name="b1",
            value=1.5,
            parameter_type="bias",
            latex_label="$b_1$",
            bounds=(0.0, 10.0),
            is_active=True,
            finite_differencing_step=0.02,
            finite_differencing_is_relative=False,
        )
        assert param.to_dict() == asdict(param)
        restored = Parameter.from_dict(param.to_dict())
        assert restored.name == param.name
        assert restored.value == param.value
        assert restored.parameter_type == param.parameter_type
        assert restored.latex_label == param.latex_label
        assert restored.bounds == param.bounds
        assert restored.is_active == param.is_active
        assert restored.finite_differencing_step == param.finite_differencing_step
        assert (
            restored.finite_differencing_is_relative
            == param.finite_differencing_is_relative
        )


class TestParameterContextManagers:
    """Tests for Parameter temporary-value context managers."""

    def test_with_value_sets_and_restores(self) -> None:
        param = Parameter(
            name="b1", value=1.5, parameter_type="bias", latex_label="$b_1$"
        )
        with param.with_value(2.0) as shifted:
            assert shifted is param
            assert param.value == 2.0
        assert param.value == 1.5

    def test_with_value_restores_on_exception(self) -> None:
        param = Parameter(
            name="b1", value=1.5, parameter_type="bias", latex_label="$b_1$"
        )
        with pytest.raises(RuntimeError, match="boom"):
            with param.with_value(2.0):
                assert param.value == 2.0
                raise RuntimeError("boom")
        assert param.value == 1.5

    def test_shift_right_relative(self) -> None:
        param = Parameter(
            name="b1",
            value=2.0,
            parameter_type="bias",
            latex_label="$b_1$",
            finite_differencing_step=0.1,
            finite_differencing_is_relative=True,
        )
        with param.shift("right"):
            assert param.value == pytest.approx(2.2)
        assert param.value == 2.0

    def test_shift_left_absolute(self) -> None:
        param = Parameter(
            name="b1",
            value=2.0,
            parameter_type="bias",
            latex_label="$b_1$",
            finite_differencing_step=0.25,
            finite_differencing_is_relative=False,
        )
        with param.shift("left"):
            assert param.value == pytest.approx(1.75)
        assert param.value == 2.0


class TestParameterHashability:
    """Tests for Parameter hashing and equality by name."""

    def test_hash_equal_for_same_name(self) -> None:
        p1 = Parameter(name="b1", value=1.5, parameter_type="bias", latex_label="$b_1$")
        p2 = Parameter(name="b1", value=2.0, parameter_type="bias", latex_label="$b_1$")
        assert hash(p1) == hash(p2)

    def test_eq_true_for_same_name(self) -> None:
        p1 = Parameter(name="b1", value=1.5, parameter_type="bias", latex_label="$b_1$")
        p2 = Parameter(name="b1", value=2.0, parameter_type="bias", latex_label="$b_1$")
        assert p1 == p2

    def test_eq_false_for_different_name(self) -> None:
        p1 = Parameter(name="b1", value=1.5, parameter_type="bias", latex_label="$b_1$")
        p2 = Parameter(name="b2", value=1.5, parameter_type="bias", latex_label="$b_2$")
        assert p1 != p2

    def test_usable_in_set(self) -> None:
        p1 = Parameter(name="b1", value=1.5, parameter_type="bias", latex_label="$b_1$")
        p2 = Parameter(name="b1", value=2.0, parameter_type="bias", latex_label="$b_1$")
        p3 = Parameter(
            name="f_NL", value=10.0, parameter_type="fnl", latex_label="$f_{NL}$"
        )
        s = {p1, p2, p3}
        assert len(s) == 2

    def test_in_operator_by_name(self) -> None:
        p1 = Parameter(name="b1", value=1.5, parameter_type="bias", latex_label="$b_1$")
        p_lookup = Parameter(
            name="b1", value=99.0, parameter_type="bias", latex_label="other"
        )
        params = (p1,)
        assert p_lookup in params

    def test_is_compatible_with_true(self) -> None:
        p1 = Parameter(
            name="b1",
            value=1.5,
            parameter_type="bias",
            latex_label="$b_1$",
            bounds=(0.0, 5.0),
            finite_differencing_step=1e-3,
            finite_differencing_is_relative=True,
        )
        p2 = Parameter(
            name="b1",
            value=9.0,
            parameter_type="bias",
            latex_label="other label",
            bounds=(0.0, 5.0),
            finite_differencing_step=1e-3,
            finite_differencing_is_relative=True,
        )
        assert p1.is_compatible_with(p2)

    def test_is_compatible_with_false_for_type(self) -> None:
        p1 = Parameter(name="x", value=1.0, parameter_type="bias", latex_label="$x$")
        p2 = Parameter(name="x", value=1.0, parameter_type="fnl", latex_label="$x$")
        assert not p1.is_compatible_with(p2)

    def test_is_compatible_with_false_for_bounds(self) -> None:
        p1 = Parameter(
            name="x", value=1.0, parameter_type="bias", latex_label="$x$", bounds=(0, 1)
        )
        p2 = Parameter(
            name="x", value=1.0, parameter_type="bias", latex_label="$x$", bounds=(0, 2)
        )
        assert not p1.is_compatible_with(p2)

    def test_is_compatible_with_false_for_fd_settings(self) -> None:
        p1 = Parameter(
            name="x",
            value=1.0,
            parameter_type="bias",
            latex_label="$x$",
            finite_differencing_step=1e-3,
            finite_differencing_is_relative=True,
        )
        p2 = Parameter(
            name="x",
            value=1.0,
            parameter_type="bias",
            latex_label="$x$",
            finite_differencing_step=1e-2,
            finite_differencing_is_relative=False,
        )
        assert not p1.is_compatible_with(p2)


class TestCosmologyParamsCAMBConversion:
    """Tests for CAMB parameter conversion."""

    @pytest.fixture
    def params(self) -> CosmologyParams:
        """Standard cosmology parameters fixture."""
        return CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96
        )

    def test_to_camb_params_basic(self, params: CosmologyParams) -> None:
        """Test basic CAMB parameter conversion."""
        camb = params.to_camb_params()
        assert camb["H0"] == 70.0
        assert pytest.approx(camb["ombh2"], rel=1e-10) == params.Omega_b_h2
        assert pytest.approx(camb["omch2"], rel=1e-10) == params.Omega_c_h2
        assert camb["ns"] == 0.96
        assert camb["As"] == 2e-9
        assert camb["nnu"] == 3.046
        assert camb["mnu"] == 0.0
        assert camb["omk"] == 0.0

    def test_to_camb_params_dark_energy(self) -> None:
        """Test CAMB conversion includes dark energy for non-standard values."""
        params = CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96, w0=-0.9, wa=0.1
        )
        camb = params.to_camb_params()
        assert "w" in camb
        assert camb["w"] == -0.9
        assert camb["wa"] == 0.1

    def test_to_camb_params_no_dark_energy_for_standard(self) -> None:
        """Test CAMB conversion excludes dark energy for standard values."""
        params = CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96
        )
        camb = params.to_camb_params()
        assert "w" not in camb


class TestCosmologyParamsCLASSConversion:
    """Tests for CLASS parameter conversion."""

    @pytest.fixture
    def params(self) -> CosmologyParams:
        """Standard cosmology parameters fixture."""
        return CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96
        )

    def test_to_class_params_basic(self, params: CosmologyParams) -> None:
        """Test basic CLASS parameter conversion."""
        class_p = params.to_class_params()
        assert class_p["h"] == 0.7
        assert pytest.approx(class_p["omega_b"], rel=1e-10) == params.Omega_b_h2
        assert pytest.approx(class_p["omega_cdm"], rel=1e-10) == params.Omega_c_h2
        assert class_p["n_s"] == 0.96
        assert class_p["A_s"] == 2e-9
        assert class_p["N_eff"] == 3.046
        assert class_p["Omega_k"] == 0.0

    def test_to_class_params_neutrino(self) -> None:
        """Test CLASS conversion includes neutrino mass when non-zero."""
        params = CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96, m_nu=0.06
        )
        class_p = params.to_class_params()
        assert "m_ncdm" in class_p
        assert class_p["m_ncdm"] == 0.06

    def test_to_class_params_no_neutrino_for_zero(self) -> None:
        """Test CLASS conversion excludes neutrino mass when zero."""
        params = CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96, m_nu=0.0
        )
        class_p = params.to_class_params()
        assert "m_ncdm" not in class_p

    def test_to_class_params_dark_energy(self) -> None:
        """Test CLASS conversion includes dark energy for non-standard values."""
        params = CosmologyParams.from_values(
            h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96, w0=-0.9, wa=0.1
        )
        class_p = params.to_class_params()
        assert "w0_fld" in class_p
        assert class_p["w0_fld"] == -0.9
        assert class_p["wa_fld"] == 0.1
        assert class_p["Omega_Lambda"] == 0
