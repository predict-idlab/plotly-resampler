"""RangeIndex coordinates must retain their step after zooming."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from plotly_resampler import EveryNthPoint, FigureResampler
from plotly_resampler.aggregation import (
    FuncAggregator,
    NoGapHandler,
    PlotlyAggregatorParser,
)


@pytest.mark.parametrize("start", [-10, 0, 100])
@pytest.mark.parametrize("step", [1, 2, 7])
@pytest.mark.parametrize("downsampler", [EveryNthPoint(), FuncAggregator(np.min)])
@pytest.mark.parametrize("slice_start", [0, 7])
def test_rangeindex_aggregation_coordinates(start, step, downsampler, slice_start):
    x = pd.RangeIndex(start, start + 40 * step, step)
    y = np.arange(len(x))
    trace = {
        "x": x,
        "y": y,
        "max_n_samples": 4,
        "downsampler": downsampler,
        "gap_handler": NoGapHandler(),
    }
    out_x, out_y, _ = PlotlyAggregatorParser.aggregate(trace, slice_start, 30)
    # Both selectors and FuncAggregator(min) return the first index of their
    # selected point/bin for this monotonically increasing y.
    np.testing.assert_array_equal(out_x, np.asarray(x)[out_y])


@pytest.mark.parametrize("step", [1, 2, 7])
@pytest.mark.parametrize("downsampler", [EveryNthPoint(), FuncAggregator(np.min)])
def test_rangeindex_zoom_patch_coordinates(step, downsampler):
    x = pd.RangeIndex(-10, -10 + 40 * step, step)
    y = np.arange(len(x))
    fig = FigureResampler(default_n_shown_samples=4)
    fig.add_trace(go.Scattergl(), hf_x=x, hf_y=y, downsampler=downsampler)
    assert isinstance(fig.hf_data[0]["x"], pd.RangeIndex)
    patch = fig.construct_update_data_patch(
        {"xaxis.range[0]": x[7], "xaxis.range[1]": x[30]}
    )
    values = {
        op["location"][-1]: op["params"]["value"]
        for op in patch.to_plotly_json()["operations"]
        if op["location"][:2] == ["data", 0]
    }
    out_x = np.asarray(values["x"])
    out_y = np.asarray(values["y"])
    assert len(out_x) <= 4
    np.testing.assert_array_equal(out_x, np.asarray(x)[out_y])
