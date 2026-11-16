"""LSST input archives preserve arrays, units and provenance."""

from dataclasses import fields

import numpy as np

from corrtracers.data.lsst import LSSTData


def test_npz_roundtrip(tmp_path):
    inputs = LSSTData(
        z=np.linspace(0.0, 4.0, 101),
        lens_dndz=np.full((10, 101), 48.0 / 10 / 4),
        source_dndz=np.full((5, 101), 27.0 / 5 / 4),
        lens_photoz_edges=np.linspace(0.2, 1.2, 11),
        source_photoz_edges=np.linspace(0.0, 4.0, 6),
        metadata={"survey": "LSST Y10", "sigma_z": {"lens": 0.03, "source": 0.05}},
        lmax=np.concatenate([np.arange(200.0, 1200.0, 100.0), np.full(5, 2000.0)]),
    )
    path = tmp_path / "lsst_y10.npz"
    inputs.to_npz(path)
    restored = LSSTData.from_npz(path)

    for attr in fields(inputs):
        if attr.name == "metadata":
            assert restored.metadata == inputs.metadata
        else:
            np.testing.assert_array_equal(
                getattr(restored, attr.name), getattr(inputs, attr.name)
            )

    np.testing.assert_allclose(
        np.trapezoid(restored.lens_dndz, restored.z, axis=1), 48.0 / 10
    )
    np.testing.assert_allclose(
        np.trapezoid(restored.source_dndz, restored.z, axis=1), 27.0 / 5
    )


def test_empty_metadata_roundtrip(tmp_path):
    inputs = LSSTData(
        z=np.array([0.0, 1.0]),
        lens_dndz=np.ones((1, 2)),
        source_dndz=np.ones((1, 2)),
        lens_photoz_edges=np.array([0.2, 1.2]),
        source_photoz_edges=np.array([0.0, 4.0]),
        lmax=np.array([300.0, 2000.0]),
    )
    path = tmp_path / "lsst.npz"
    inputs.to_npz(path)
    assert LSSTData.from_npz(path).metadata == {}
