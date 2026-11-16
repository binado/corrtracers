"""BBH archives preserve physical densities and optional localization beams."""

from dataclasses import fields

import numpy as np
import pytest

from corrtracers.data.bbh import BBHData


@pytest.mark.parametrize("localization", [None, np.array([0.1, 1.0])])
def test_npz_roundtrip(tmp_path, localization):
    inputs = BBHData(
        dl=np.linspace(10.0, 1000.0, 101),
        dndl=np.full((2, 101), 5.0 / 990.0),
        lmin=np.array([5, 10]),
        lmax=np.array([130.0, 171.0]),
        localization_deg2=localization,
        metadata={"network": "ET 2L + 2CE", "observation_time_years": 5.0},
    )
    path = tmp_path / "bbh.npz"
    inputs.to_npz(path)
    restored = BBHData.from_npz(path)
    for attr in fields(inputs):
        if attr.name == "metadata":
            assert restored.metadata == inputs.metadata
        elif getattr(inputs, attr.name) is None:
            assert getattr(restored, attr.name) is None
        else:
            np.testing.assert_array_equal(
                getattr(restored, attr.name), getattr(inputs, attr.name)
            )
    np.testing.assert_allclose(np.trapezoid(restored.dndl, restored.dl, axis=1), 5.0)
