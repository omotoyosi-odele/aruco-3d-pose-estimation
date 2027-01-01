import numpy as np
import pandas as pd
import pytest

from analyse_physical import rescale_marker_size


def observations():
    return pd.DataFrame({
        "width_depth_cm": [100., 50.],
        "approx_depth_cm": [98., np.nan],
        "pnp_depth_cm": [99., 51.],
        "pnp_x_cm": [-5., 0.],
        "pnp_y_cm": [3., 2.],
        "reference_depth_cm": [100., 50.],
        "pnp_inclination_deg": [10., 25.],
        "orientation_status": ["AMBIGUOUS", "NOT_FLAGGED"],
        "marker_size_cm": [9.19, 9.19],
    })


def test_rescaling_preserves_raw_and_references():
    raw = observations()
    baseline = raw.copy(deep=True)
    corrected = rescale_marker_size(raw, 9.19, 9.4)
    factor = 9.4 / 9.19
    for name in ("width_depth_cm", "approx_depth_cm", "pnp_depth_cm", "pnp_x_cm", "pnp_y_cm"):
        np.testing.assert_allclose(corrected[name], raw[name] * factor)
    for name in ("reference_depth_cm", "pnp_inclination_deg", "orientation_status", "marker_size_cm"):
        pd.testing.assert_series_equal(corrected[name], raw[name])
    pd.testing.assert_frame_equal(raw, baseline)


def test_rescaling_rejects_wrong_source_size():
    with pytest.raises(ValueError, match="metadata"):
        rescale_marker_size(observations(), 9.4, 9.19)


def test_rescaling_requires_positive_finite_sizes():
    with pytest.raises(ValueError, match="positive and finite"):
        rescale_marker_size(observations(), 0, 9.4)
    with pytest.raises(ValueError, match="positive and finite"):
        rescale_marker_size(observations(), 9.19, float("nan"))
