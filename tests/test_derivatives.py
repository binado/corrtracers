from typing import Mapping

import numpy as np

from corrtracers.derivatives import compute_cl_derivatives
from corrtracers.params import Parameter


def test_compute_cl_derivatives_with_mapping_evaluator() -> None:
    params = [
        Parameter(name="p1", value=1.0, latex_label="p1"),
        Parameter(name="p2", value=2.0, latex_label="p2"),
    ]

    def evaluator(values: Mapping[str, float]) -> np.ndarray:
        return np.array([[[values["p1"] + 2.0 * values["p2"]]]])

    names, derivatives = compute_cl_derivatives(
        parameters=params,
        cl_evaluator=evaluator,
        delta=1e-6,
        relative=False,
    )

    assert names == ["p1", "p2"]
    assert derivatives.shape == (2, 1, 1, 1)
    assert np.allclose(derivatives[0, 0, 0, 0], 1.0, rtol=1e-6, atol=1e-8)
    assert np.allclose(derivatives[1, 0, 0, 0], 2.0, rtol=1e-6, atol=1e-8)
