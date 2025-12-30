from typing import TYPE_CHECKING

import numpy as np
import pytest

from corrtracers.surveys import (
    CMBLensingSurvey,
    GWSurvey,
    NumberCountsSurvey,
    Survey,
)
from corrtracers.surveys.cmb import CMBLensingNoiseData

if TYPE_CHECKING:
    from corrtracers.cosmology import BaseCosmology


def test_survey_base_validation() -> None:
    """Test validation in Survey base class."""

    # Valid sky area
    class ConcreteSurvey(Survey):
        pass

    s = ConcreteSurvey("Valid", sky_area=1.0)
    assert s.sky_area == 1.0

    # Negative sky area
    with pytest.raises(ValueError, match="Sky area must be positive"):
        ConcreteSurvey("Invalid", sky_area=-1.0)

    # Sky area > 4pi
    with pytest.raises(ValueError, match="Sky area cannot exceed"):
        ConcreteSurvey("Invalid", sky_area=20.0)


@pytest.mark.parametrize("survey_name", ["DESI", "4HS", "LSST"])
def test_number_counts_survey_from_file(
    survey_name: str, cosmology: "BaseCosmology"
) -> None:
    """Test loading NumberCountsSurvey from file."""
    survey = NumberCountsSurvey.from_file(survey_name, cosmology)

    assert isinstance(survey, NumberCountsSurvey)
    assert survey.name == survey_name
    assert survey.z.size > 0
    assert survey.nz.size > 0
    assert survey.z.size == survey.nz.size
    assert survey.sky_area > 0

    # Check normalization
    # The normalized_nz should integrate to roughly 1
    norm = np.trapezoid(survey.normalized_nz, survey.z)
    assert np.isclose(norm, 1.0)

    # Check total number
    total_number = np.trapezoid(survey.nz, survey.z)
    assert np.isclose(total_number, survey.total_number)
    assert survey.total_number > 0


def test_number_counts_survey_unknown(cosmology: "BaseCosmology") -> None:
    """Test error for unknown survey."""
    with pytest.raises(ValueError, match="Unknown survey name"):
        NumberCountsSurvey.from_file("UNKNOWN_SURVEY", cosmology)


@pytest.mark.parametrize("survey_enum", CMBLensingNoiseData)
def test_cmb_lensing_survey_from_file(survey_enum: CMBLensingNoiseData) -> None:
    """Test loading CMBLensingSurvey from file."""
    survey_name = survey_enum.name
    survey = CMBLensingSurvey.from_noise_file(survey_name)

    assert isinstance(survey, CMBLensingSurvey)
    assert survey.name == survey_name

    # Check interpolation
    ells = np.linspace(100, 2000, 10)
    noise = survey.noise_spectrum(ells)
    assert noise.shape == ells.shape
    assert np.all(noise > 0)


def test_cmb_lensing_survey_unknown() -> None:
    """Test error for unknown CMB survey."""
    with pytest.raises(ValueError, match="Unrecognized survey"):
        CMBLensingSurvey.from_noise_file("UNKNOWN_CMB")


def test_gw_survey_from_file(cosmology: "BaseCosmology") -> None:
    """Test loading GWSurvey from file."""
    # GWSurvey requires a cosmology instance for distance calculations
    n_events = 1000
    survey = GWSurvey.from_gwtc_file(cosmology, n_events=n_events)

    assert isinstance(survey, GWSurvey)
    assert survey.name == "GWTC"
    assert survey.n_events == n_events
    assert survey.total_number == n_events
    assert survey.sky_area == 4 * np.pi

    # Check data loaded
    assert survey.z.size > 0
    assert survey.nz.size > 0


def test_shot_noise_calculation() -> None:
    """Test shot noise calculation."""
    # Create a simple survey
    z = np.linspace(0.1, 1.0, 100)
    nz = np.ones_like(z)  # Constant density
    sky_area = 1000.0 * (np.pi / 180) ** 2

    survey = NumberCountsSurvey("Test", z, nz, sky_area)

    sn = survey.shot_noise()
    assert sn > 0

    # Shot noise should be sky_area / N_tot (inverse angular number density)
    n_tot = survey.total_number
    assert np.isclose(sn, survey.sky_area / n_tot)
