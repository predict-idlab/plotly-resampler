import numpy as np
import pandas as pd
import pytest
from pytest_lazyfixture import lazy_fixture as lf

from plotly_resampler.aggregation import (
    LTTB,
    EveryNthPoint,
    FuncAggregator,
    MedDiffGapHandler,
    MinMaxAggregator,
    MinMaxLTTB,
    MinMaxOverlapAggregator,
    NoGapHandler,
)

from .utils import construct_index, wrap_aggregate


# ------------------------------- DatapointSelector ----------------------------------
@pytest.mark.parametrize(
    "downsampler",
    [
        # NOTE:-> the current LTTB based aggregators need an `x`
        # LTTB,  MinMaxLTTB,
        EveryNthPoint,
        MinMaxAggregator,
        MinMaxOverlapAggregator,
    ],
)
# NOTE: -> categorical series it's values is not of dtype array; but the
# PlotlyAggregatorParser is able to deal with this
@pytest.mark.parametrize("series", [lf("float_series"), lf("bool_series")])
def test_arg_downsample_no_x(series, downsampler):
    for n in np.random.randint(100, len(series), 6):
        # make sure n is even (required for MinMax downsampler)
        n = n - (n % 2)
        indices = downsampler().arg_downsample(series.values, n_out=n)
        assert len(indices) <= n + (n % 2)


@pytest.mark.parametrize(
    "downsampler",
    [
        LTTB,
        MinMaxLTTB,
        EveryNthPoint,
        MinMaxAggregator,
        MinMaxOverlapAggregator,
    ],
)
@pytest.mark.parametrize("series", [lf("float_series"), lf("bool_series")])
@pytest.mark.parametrize(
    "index_type", ["range", "datetime", "timedelta", "float", "int"]
)
def test_arg_downsample_x(series, downsampler, index_type):
    series = series.copy()
    series.index = construct_index(series, index_type)
    for n_out in np.random.randint(100, len(series), 6):
        # make sure n is even (required for MinMax downsampler)
        n_out = n_out - (n_out % 2)
        indices = downsampler().arg_downsample(
            series.index.values, series.values, n_out=n_out
        )
        assert len(indices) <= n_out + (n_out % 2)


@pytest.mark.parametrize(
    "downsampler",
    [EveryNthPoint, LTTB, MinMaxAggregator, MinMaxLTTB, MinMaxOverlapAggregator],
)
@pytest.mark.parametrize("series", [lf("float_series"), lf("bool_series")])
@pytest.mark.parametrize(
    "index_type", ["range", "datetime", "timedelta", "float", "int"]
)
def test_arg_downsample_empty_series(downsampler, series, index_type):
    series = series.copy()
    series.index = construct_index(series, index_type)
    empty_series = series.iloc[0:0]
    idxs = downsampler().arg_downsample(
        empty_series.index.values, empty_series.values, n_out=1_000
    )
    assert len(idxs) == 0


@pytest.mark.parametrize(
    "downsampler",
    [EveryNthPoint, MinMaxAggregator, MinMaxLTTB, MinMaxOverlapAggregator],
)
@pytest.mark.parametrize("series", [lf("float_series"), lf("bool_series")])
def test_arg_downsample_no_x_empty_series(downsampler, series):
    empty_series = series.iloc[0:0]
    idxs = downsampler().arg_downsample(empty_series.values, n_out=1_000)
    assert len(idxs) == 0


@pytest.mark.parametrize(
    "downsampler",
    [EveryNthPoint, LTTB, MinMaxAggregator, MinMaxLTTB, MinMaxOverlapAggregator],
)
@pytest.mark.parametrize("gap_handler", [MedDiffGapHandler, NoGapHandler])
@pytest.mark.parametrize(
    "series",
    [lf("float_series"), lf("cat_series"), lf("bool_series")],
)
@pytest.mark.parametrize(
    "index_type", ["range", "datetime", "timedelta", "float", "int"]
)
def test_wrap_aggregate(downsampler, gap_handler, series, index_type):
    series = series.copy()
    series.index = construct_index(series, index_type)
    np.random.seed(42)
    for n in np.random.randint(100, len(series) // 2, 6):
        # make sure n is even (required for MinMax downsampler)
        n = n - (n % 2)
        x_agg, y_agg, indices = wrap_aggregate(
            hf_x=series.index,
            hf_y=series.values,
            downsampler=downsampler(),
            gap_handler=gap_handler(),
            n_out=n,
        )
        assert not pd.Series(y_agg).isna().any()
        assert len(x_agg) == len(y_agg) == len(indices)
        assert len(y_agg) <= n + (n % 2)


@pytest.mark.parametrize(
    "downsampler",
    [EveryNthPoint, LTTB, MinMaxAggregator, MinMaxLTTB, MinMaxOverlapAggregator],
)
@pytest.mark.parametrize("gap_handler", [MedDiffGapHandler, NoGapHandler])
@pytest.mark.parametrize("series", [lf("float_series"), lf("bool_series")])
@pytest.mark.parametrize(
    "index_type", ["range", "datetime", "timedelta", "float", "int"]
)
def test_wrap_aggregate_empty_series(downsampler, gap_handler, series, index_type):
    empty_series = series.copy()
    empty_series.index = construct_index(empty_series, index_type)
    empty_series = empty_series.iloc[0:0]
    x_agg, y_agg, indices = wrap_aggregate(
        hf_x=empty_series.index,
        hf_y=empty_series.values,
        downsampler=downsampler(),
        gap_handler=gap_handler(),
        n_out=1000,
    )
    assert len(x_agg) == len(y_agg) == len(indices) == 0


@pytest.mark.parametrize(
    "downsampler",
    [EveryNthPoint, LTTB, MinMaxAggregator, MinMaxLTTB, MinMaxOverlapAggregator],
)
@pytest.mark.parametrize(
    "series", [lf("float_series"), lf("bool_series"), lf("cat_series")]
)
def test_wrap_aggregate_x_gaps(downsampler, series):
    series = series.copy()
    # Create a range-index with some gaps in it
    idx = np.arange(len(series))
    idx[1000:] += 1000
    idx[2000:] += 1500
    idx[8000:] += 2500
    series.index = idx

    x_agg, y_agg, indices = wrap_aggregate(
        hf_x=series.index,
        hf_y=series.values,
        downsampler=downsampler(),
        gap_handler=MedDiffGapHandler(),
        n_out=100,
    )
    assert len(x_agg) == len(y_agg) == len(indices)
    assert pd.Series(y_agg).isna().sum() >= 3


@pytest.mark.parametrize(
    "downsampler",
    [EveryNthPoint, LTTB, MinMaxAggregator, MinMaxLTTB, MinMaxOverlapAggregator],
)
@pytest.mark.parametrize("series", [lf("float_series")])
def test_wrap_aggregate_x_gaps_float_fill_value(downsampler, series):
    idx = np.arange(len(series))
    idx[1000:] += 1000
    idx[2000:] += 1500
    idx[8000:] += 2500
    series.index = idx
    # 1. test with the default fill value (i.e., None)
    x_agg, y_agg, indices = wrap_aggregate(
        hf_x=series.index,
        # add a constant to the series to ensure that the fill value is not used
        hf_y=series.values + 1000,
        downsampler=downsampler(),
        gap_handler=MedDiffGapHandler(),
        n_out=100,
    )
    assert len(x_agg) == len(y_agg) == len(indices)
    assert pd.Series(y_agg).isnull().sum() == 3
    # 2. test with a custom default fill value (i.e., 0)
    x_agg, y_agg, indices = wrap_aggregate(
        hf_x=series.index,
        # add a constant to the series to ensure that the fill value is not used
        hf_y=series.values + 1000,
        downsampler=downsampler(),
        gap_handler=MedDiffGapHandler(fill_value=0),
        n_out=100,
    )
    assert len(x_agg) == len(y_agg) == len(indices)
    assert pd.Series(y_agg == 0).sum() == 3


@pytest.mark.parametrize(
    "downsampler", [EveryNthPoint, LTTB, MinMaxLTTB, MinMaxOverlapAggregator]
)
@pytest.mark.parametrize("gap_handler", [MedDiffGapHandler, NoGapHandler])
@pytest.mark.parametrize(
    "series", [lf("float_series"), lf("bool_series"), lf("cat_series")]
)
def test_wrap_aggregate_range_index_data_point_selection(
    downsampler, gap_handler, series
):
    series = series.copy()
    series.index = pd.RangeIndex(start=-20_000, stop=-20_000 + len(series))
    x_agg, y_agg, indices = wrap_aggregate(
        hf_x=series.index,
        hf_y=series.values,
        downsampler=downsampler(),
        gap_handler=gap_handler(),
        n_out=100,
    )
    assert len(x_agg) == len(y_agg) == len(indices)
    assert x_agg[0] == -20_000


# ------------------------------- NAN handling -------------------------------
@pytest.mark.parametrize("downsampler", [MinMaxLTTB, MinMaxAggregator])
@pytest.mark.parametrize("series", [lf("float_series")])
def test_nan_behavior(series, downsampler):
    series = series.copy()
    series.iloc[1 + np.random.choice(len(series) - 2, 100, replace=False)] = np.nan

    # OMIT -> no NaNs in the output
    for n in np.random.randint(100, len(series), 6):
        x_agg, y_agg, indices = wrap_aggregate(
            hf_x=series.index,
            hf_y=series.values,
            downsampler=downsampler(nan_policy="omit"),
            gap_handler=NoGapHandler(),
            n_out=100,
        )
        assert not pd.Series(y_agg).isna().any()
        assert len(x_agg) == len(y_agg) == len(indices)
        assert len(y_agg) <= n + (n % 2)

    # KEEP -> NaN will be returned in the output
    for n in np.random.randint(100, len(series), 6):
        x_agg, y_agg, indices = wrap_aggregate(
            hf_x=series.index,
            hf_y=series.values,
            downsampler=downsampler(nan_policy="keep"),
            gap_handler=NoGapHandler(),
            n_out=100,
        )
        assert pd.Series(y_agg).isna().any()
        assert len(x_agg) == len(y_agg) == len(indices)
        assert len(y_agg) <= n + (n % 2)

    ## INVALID nan_policy -> should raise a ValueError
    with pytest.raises(ValueError):
        wrap_aggregate(
            hf_x=series.index,
            hf_y=series.values,
            downsampler=downsampler(nan_policy="invalid"),
            gap_handler=NoGapHandler(),
            n_out=100,
        )


# # ------------------------------- DataAggregator -------------------------------
@pytest.mark.parametrize("agg_func", [np.mean])  # np.median, sum])
@pytest.mark.parametrize("series", [lf("float_series"), lf("bool_series")])
@pytest.mark.parametrize(
    "index_type", ["range", "datetime", "timedelta", "float", "int"]
)
def test_func_aggregator_float_time_data(series, index_type, agg_func):
    # TIME indexed data -> resampled output should be same size as n_out
    series = series.copy()
    series.index = construct_index(series, index_type)
    for n in np.random.randint(100, len(series), 6):
        x_agg, y_agg, indices = wrap_aggregate(
            hf_x=series.index,
            hf_y=series.values,
            downsampler=FuncAggregator(aggregation_func=agg_func),
            gap_handler=NoGapHandler(),
            n_out=100,
        )
        assert not pd.Series(y_agg).isna().any()
        assert len(x_agg) == len(y_agg) == len(indices)
        assert len(y_agg) <= n + (n % 2)


def test_func_aggregator_categorical_time_data(cat_series):
    # TIME indexed data -> resampled output should be same size as n_out
    cat_series.index = pd.date_range("1/1/2020", periods=len(cat_series), freq="1s")

    def cat_count(x):
        return len(np.unique(x))

    for n in np.random.randint(100, len(cat_series), 3):
        agg_x, agg_y = FuncAggregator(aggregation_func=cat_count).aggregate(
            cat_series.index.values, cat_series.values.codes, n_out=n
        )
        assert not np.isnan(agg_y).any()
        assert len(agg_x) <= n + 1


def test_func_aggregator_invalid_input_data(cat_series):
    # note: it is the user's responsibility to ensure that the input data is valid
    def treat_string_as_numeric_data(x):
        return np.mean(x)

    n = np.random.randint(100, len(cat_series) / 3)
    with pytest.raises(TypeError):
        FuncAggregator(aggregation_func=treat_string_as_numeric_data).aggregate(
            cat_series.index.values, cat_series.to_numpy(), n_out=n
        )


def test_funcAggregator_no_x():
    n = 1_000_000
    x = np.arange(n)
    y = np.sin(x / (x.shape[0] / 30)) + np.random.randn(n)

    fa = FuncAggregator(np.mean)
    for n_out in np.random.randint(500, 1_000, size=3):
        fa.aggregate(y, n_out=n_out)


def test_funcAggregator_x_includes_last_sample():
    # the last sample should end up in the last bin, just as when no x is passed
    y = np.arange(10, dtype="float")
    y[-1] = 100
    fa = FuncAggregator(np.max)
    for x in [np.arange(10), pd.date_range("1/1/2020", periods=10, freq="1s").values]:
        _, y_agg = fa.aggregate(x, y, n_out=2)
        assert y_agg.tolist() == [4, 100]
    assert fa.aggregate(y, n_out=2)[1].tolist() == [4, 100]


@pytest.mark.parametrize(
    "series",
    [
        lf("float_series"),
        lf("bool_series"),
    ],  # , lf("cat_series")] # TODO: not supported yet
)
def test_wrap_aggregate_range_index_func_aggregator(series):
    series = series.copy()
    series.index = pd.RangeIndex(start=-20_000, stop=-20_000 + len(series))
    x_agg, y_agg, indices = wrap_aggregate(
        hf_x=series.index,
        hf_y=series.values,
        downsampler=FuncAggregator(np.median),
        n_out=100,
    )
    assert len(x_agg) == len(y_agg) == len(indices)
    assert x_agg[0] == -20_000


# ------------------------------- MinMaxLTTB -------------------------------
def test_MinMaxLTTB_size():
    # This test was made to certainly trigger the threshold for the MinMaxLTTB algorithm
    n = 12_000_000
    x = np.arange(n)
    y = np.sin(x / (x.shape[0] / 30)) + np.random.randn(n)
    mmltb = MinMaxLTTB()
    for n_out in np.random.randint(500, 1_000, size=3):
        assert n_out == mmltb._arg_downsample(x, y, n_out).shape[0]


# TODO: add tests for all the supported data types?
