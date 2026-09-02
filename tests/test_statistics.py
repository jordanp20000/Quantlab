"""Test suite for the math_engine.statistics module.

These tests verify that each statistical function produces correct
results for known inputs, handles edge cases gracefully, and works
with both pandas Series and numpy arrays / lists.
"""

import logging
import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure src is on the path (mirrors conftest.py behavior)
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from math_engine import MathEngine
from math_engine.information_theory import rolling_entropy
from math_engine.statistics import (
    autocorrelation,
    correlation,
    covariance,
    entropy,
    ewma,
    kurtosis,
    mean_absolute_deviation,
    rolling_quantile,
    rolling_variance,
    rolling_zscore,
    skewness,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_series() -> pd.Series:
    """A simple deterministic series for testing."""
    return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])


@pytest.fixture
def noisy_series() -> pd.Series:
    """A series with some noise for testing."""
    np.random.seed(42)
    return pd.Series(np.random.randn(100))


@pytest.fixture
def series_with_nan() -> pd.Series:
    """A series with NaN values."""
    return pd.Series([1.0, 2.0, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0, 10.0])


@pytest.fixture
def constant_series() -> pd.Series:
    """A constant series (all values the same)."""
    return pd.Series([5.0, 5.0, 5.0, 5.0, 5.0])


def test_math_engine_skips_square_only_linear_algebra_on_rectangular_data(caplog: pytest.LogCaptureFixture) -> None:
    """Rectangular numeric tables should avoid noisy square-matrix warnings."""
    df = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0],
        "b": [5.0, 6.0, 7.0, 8.0],
        "c": [9.0, 10.0, 11.0, 12.0],
    })

    with caplog.at_level(logging.WARNING):
        MathEngine(df).run()

    messages = [record.getMessage() for record in caplog.records]
    assert not any("matrix_determinant failed" in message for message in messages)
    assert not any("matrix_trace failed" in message for message in messages)
    assert not any("eigenvalues failed" in message for message in messages)


# ---------------------------------------------------------------------------
# Rolling z-score
# ---------------------------------------------------------------------------


class TestRollingZScore:
    """Tests for rolling_zscore."""

    def test_returns_series(self, simple_series: pd.Series) -> None:
        """rolling_zscore should return a pandas Series."""
        result = rolling_zscore(simple_series, window=5)
        assert isinstance(result, pd.Series)

    def test_correct_values(self, simple_series: pd.Series) -> None:
        """Rolling z-score should match manual calculation."""
        window = 5
        result = rolling_zscore(simple_series, window=window)
        # The last value should be (10 - mean(6,7,8,9,10)) / std(6,7,8,9,10)
        expected_mean = simple_series.iloc[-window:].mean()
        expected_std = simple_series.iloc[-window:].std()
        expected = (10.0 - expected_mean) / expected_std
        assert result.iloc[-1] == pytest.approx(expected)

    def test_first_window_minus_one_is_nan(self, simple_series: pd.Series) -> None:
        """The first (window - 1) values should be NaN."""
        result = rolling_zscore(simple_series, window=5)
        assert result.iloc[:4].isna().all()

    def test_accepts_numpy_array(self, simple_series: pd.Series) -> None:
        """rolling_zscore should accept a numpy array."""
        result = rolling_zscore(simple_series.to_numpy(), window=5)
        assert isinstance(result, pd.Series)

    def test_accepts_list(self, simple_series: pd.Series) -> None:
        """rolling_zscore should accept a plain list."""
        result = rolling_zscore(simple_series.tolist(), window=5)
        assert isinstance(result, pd.Series)

    def test_constant_series_returns_nan(self, constant_series: pd.Series) -> None:
        """A constant series has zero std, so z-score should be NaN."""
        result = rolling_zscore(constant_series, window=3)
        # std of constant values is 0, so z-score is NaN
        assert result.iloc[-1] != result.iloc[-1]  # NaN check


# ---------------------------------------------------------------------------
# EWMA
# ---------------------------------------------------------------------------


class TestEWMA:
    """Tests for ewma."""

    def test_returns_series(self, simple_series: pd.Series) -> None:
        """ewma should return a pandas Series."""
        result = ewma(simple_series, span=5)
        assert isinstance(result, pd.Series)

    def test_first_value_equals_input(self, simple_series: pd.Series) -> None:
        """The first EWMA value should equal the first input value."""
        result = ewma(simple_series, span=5)
        assert result.iloc[0] == pytest.approx(simple_series.iloc[0])

    def test_matches_pandas(self, simple_series: pd.Series) -> None:
        """ewma should match pandas' built-in ewm."""
        result = ewma(simple_series, span=5)
        expected = simple_series.ewm(span=5, adjust=False).mean()
        pd.testing.assert_series_equal(result, expected)

    def test_larger_span_smoother(self, noisy_series: pd.Series) -> None:
        """A larger span should produce a smoother (lower-variance) result."""
        result_small = ewma(noisy_series, span=5)
        result_large = ewma(noisy_series, span=50)
        assert result_large.std() < result_small.std()


# ---------------------------------------------------------------------------
# Covariance
# ---------------------------------------------------------------------------


class TestCovariance:
    """Tests for covariance."""

    def test_scalar_matches_pandas(self, simple_series: pd.Series) -> None:
        """Scalar covariance should match pandas' cov."""
        s2 = pd.Series([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
        result = covariance(simple_series, s2)
        assert isinstance(result, float)  # scalar mode (no window)
        expected = simple_series.cov(s2)
        assert result == pytest.approx(expected)

    def test_rolling_returns_series(self, simple_series: pd.Series) -> None:
        """Rolling covariance should return a Series."""
        s2 = pd.Series([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
        result = covariance(simple_series, s2, window=5)
        assert isinstance(result, pd.Series)

    def test_perfect_positive_covariance(self, simple_series: pd.Series) -> None:
        """Perfectly correlated series should have positive covariance."""
        s2 = simple_series * 2
        result = covariance(simple_series, s2)
        assert isinstance(result, (float, np.floating))
        assert result > 0

    def test_accepts_numpy_arrays(self, simple_series: pd.Series) -> None:
        """covariance should accept numpy arrays."""
        s2 = simple_series * 2
        result = covariance(simple_series.to_numpy(), s2.to_numpy())
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------


class TestCorrelation:
    """Tests for correlation."""

    def test_perfect_positive(self, simple_series: pd.Series) -> None:
        """Perfectly correlated series should have correlation 1.0."""
        s2 = simple_series * 2
        result = correlation(simple_series, s2)
        assert isinstance(result, float)  # scalar mode (no window)
        assert result == pytest.approx(1.0)

    def test_perfect_negative(self, simple_series: pd.Series) -> None:
        """Perfectly anti-correlated series should have correlation -1.0."""
        s2 = -simple_series
        result = correlation(simple_series, s2)
        assert isinstance(result, float)  # scalar mode (no window)
        assert result == pytest.approx(-1.0)

    def test_rolling_returns_series(self, simple_series: pd.Series) -> None:
        """Rolling correlation should return a Series."""
        s2 = simple_series * 2
        result = correlation(simple_series, s2, window=5)
        assert isinstance(result, pd.Series)

    def test_scalar_matches_pandas(self, simple_series: pd.Series) -> None:
        """Scalar correlation should match pandas' corr."""
        s2 = pd.Series([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
        result = correlation(simple_series, s2)
        expected = simple_series.corr(s2)
        assert isinstance(result, float)  # scalar mode (no window)
        assert result == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Skewness
# ---------------------------------------------------------------------------


class TestSkewness:
    """Tests for skewness."""

    def test_scalar_matches_pandas(self, simple_series: pd.Series) -> None:
        """Scalar skewness should match pandas' skew."""
        result = skewness(simple_series)
        expected = simple_series.skew()
        assert result == pytest.approx(expected)

    def test_rolling_returns_series(self, simple_series: pd.Series) -> None:
        """Rolling skewness should return a Series."""
        result = skewness(simple_series, window=5)
        assert isinstance(result, pd.Series)

    def test_symmetric_series_near_zero(self, simple_series: pd.Series) -> None:
        """A symmetric series should have near-zero skewness."""
        result = skewness(simple_series)
        assert abs(result) < 0.5  # roughly symmetric

    def test_right_skewed_positive(self) -> None:
        """A right-skewed series should have positive skewness."""
        s = pd.Series([1, 1, 1, 1, 1, 1, 1, 1, 1, 100])
        result = skewness(s)
        assert result > 0


# ---------------------------------------------------------------------------
# Kurtosis
# ---------------------------------------------------------------------------


class TestKurtosis:
    """Tests for kurtosis."""

    def test_scalar_matches_pandas(self, simple_series: pd.Series) -> None:
        """Scalar kurtosis should match pandas' kurt."""
        result = kurtosis(simple_series)
        expected = simple_series.kurt()
        assert result == pytest.approx(expected)

    def test_rolling_returns_series(self, simple_series: pd.Series) -> None:
        """Rolling kurtosis should return a Series."""
        result = kurtosis(simple_series, window=5)
        assert isinstance(result, pd.Series)

    def test_normal_like_near_zero(self, noisy_series: pd.Series) -> None:
        """Normal-like data should have kurtosis near 0 (Fisher)."""
        result = kurtosis(noisy_series)
        assert abs(result) < 1.0


# ---------------------------------------------------------------------------
# Rolling variance
# ---------------------------------------------------------------------------


class TestRollingVariance:
    """Tests for rolling_variance."""

    def test_returns_series(self, simple_series: pd.Series) -> None:
        """rolling_variance should return a pandas Series."""
        result = rolling_variance(simple_series, window=5)
        assert isinstance(result, pd.Series)

    def test_correct_values(self, simple_series: pd.Series) -> None:
        """Rolling variance should match manual calculation."""
        window = 5
        result = rolling_variance(simple_series, window=window)
        expected = simple_series.iloc[-window:].var()
        assert result.iloc[-1] == pytest.approx(expected)

    def test_first_window_minus_one_is_nan(self, simple_series: pd.Series) -> None:
        """The first (window - 1) values should be NaN."""
        result = rolling_variance(simple_series, window=5)
        assert result.iloc[:4].isna().all()


# ---------------------------------------------------------------------------
# Mean Absolute Deviation
# ---------------------------------------------------------------------------


class TestMeanAbsoluteDeviation:
    """Tests for mean_absolute_deviation."""

    def test_scalar_matches_manual(self, simple_series: pd.Series) -> None:
        """Scalar MAD should match manual calculation."""
        result = mean_absolute_deviation(simple_series)
        expected = (simple_series - simple_series.mean()).abs().mean()
        assert result == pytest.approx(float(expected))

    def test_rolling_returns_series(self, simple_series: pd.Series) -> None:
        """Rolling MAD should return a Series."""
        result = mean_absolute_deviation(simple_series, window=5)
        assert isinstance(result, pd.Series)

    def test_constant_series_zero(self, constant_series: pd.Series) -> None:
        """A constant series should have MAD of 0."""
        result = mean_absolute_deviation(constant_series)
        assert result == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Entropy
# ---------------------------------------------------------------------------


class TestEntropy:
    """Tests for entropy."""

    def test_constant_series_zero(self, constant_series: pd.Series) -> None:
        """A constant series should have entropy 0."""
        result = entropy(constant_series)
        assert result == pytest.approx(0.0)

    def test_uniform_distribution_higher(self) -> None:
        """A uniform distribution should have higher entropy than a
        concentrated one."""
        uniform = pd.Series(np.linspace(0, 100, 100))
        concentrated = pd.Series([50.0] * 90 + [0.0, 100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        assert entropy(uniform) > entropy(concentrated)

    def test_empty_series_zero(self) -> None:
        """An empty series should have entropy 0."""
        result = entropy(pd.Series([], dtype=float))
        assert result == pytest.approx(0.0)

    def test_returns_float(self, simple_series: pd.Series) -> None:
        """entropy should return a float."""
        result = entropy(simple_series)
        assert isinstance(result, float)

    def test_custom_base(self, simple_series: pd.Series) -> None:
        """entropy should respect the base parameter."""
        result_default = entropy(simple_series, base=2.0)
        result_nats = entropy(simple_series, base=np.e)
        # nats should be larger than bits by a factor of ln(2)
        assert result_nats == pytest.approx(result_default * np.log(2))


# ---------------------------------------------------------------------------
# Autocorrelation
# ---------------------------------------------------------------------------


class TestAutocorrelation:
    """Tests for autocorrelation."""

    def test_returns_float(self, simple_series: pd.Series) -> None:
        """autocorrelation should return a float."""
        result = autocorrelation(simple_series, lag=1)
        assert isinstance(result, float)

    def test_matches_pandas(self, simple_series: pd.Series) -> None:
        """autocorrelation should match pandas' autocorr."""
        result = autocorrelation(simple_series, lag=1)
        expected = simple_series.autocorr(lag=1)
        assert result == pytest.approx(expected)

    def test_too_short_returns_nan(self) -> None:
        """A series shorter than lag+1 should return NaN."""
        s = pd.Series([1.0, 2.0])
        result = autocorrelation(s, lag=5)
        assert np.isnan(result)

    def test_negative_lag_raises(self, simple_series: pd.Series) -> None:
        """A negative lag should raise ValueError."""
        with pytest.raises(ValueError):
            autocorrelation(simple_series, lag=-1)

    def test_perfect_autocorrelation(self) -> None:
        """A perfectly periodic series should have high autocorrelation."""
        s = pd.Series([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
        result = autocorrelation(s, lag=2)
        assert result == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Rolling quantile
# ---------------------------------------------------------------------------


class TestRollingQuantile:
    """Tests for rolling_quantile."""

    def test_returns_series(self, simple_series: pd.Series) -> None:
        """rolling_quantile should return a pandas Series."""
        result = rolling_quantile(simple_series, quantile=0.5, window=5)
        assert isinstance(result, pd.Series)

    def test_median_correct(self, simple_series: pd.Series) -> None:
        """Rolling median should match manual calculation."""
        window = 5
        result = rolling_quantile(simple_series, quantile=0.5, window=window)
        expected = simple_series.iloc[-window:].quantile(0.5)
        assert result.iloc[-1] == pytest.approx(expected)

    def test_first_window_minus_one_is_nan(self, simple_series: pd.Series) -> None:
        """The first (window - 1) values should be NaN."""
        result = rolling_quantile(simple_series, quantile=0.5, window=5)
        assert result.iloc[:4].isna().all()

    def test_quantile_0_matches_min(self, simple_series: pd.Series) -> None:
        """Rolling 0-quantile should match rolling min."""
        result = rolling_quantile(simple_series, quantile=0.0, window=5)
        expected = simple_series.rolling(window=5).min()
        pd.testing.assert_series_equal(result, expected)

    def test_quantile_1_matches_max(self, simple_series: pd.Series) -> None:
        """Rolling 1-quantile should match rolling max."""
        result = rolling_quantile(simple_series, quantile=1.0, window=5)
        expected = simple_series.rolling(window=5).max()
        pd.testing.assert_series_equal(result, expected)


# ---------------------------------------------------------------------------
# Input type flexibility
# ---------------------------------------------------------------------------


class TestInputTypes:
    """Tests that functions accept various input types."""

    def test_all_functions_accept_list(self, simple_series: pd.Series) -> None:
        """All functions should accept a plain Python list."""
        data = simple_series.tolist()
        assert isinstance(rolling_zscore(data, window=5), pd.Series)
        assert isinstance(ewma(data, span=5), pd.Series)
        assert isinstance(rolling_variance(data, window=5), pd.Series)
        assert isinstance(rolling_quantile(data, window=5), pd.Series)
        assert isinstance(skewness(data), float)
        assert isinstance(kurtosis(data), float)
        assert isinstance(mean_absolute_deviation(data), float)
        assert isinstance(entropy(data), float)
        assert isinstance(autocorrelation(data, lag=1), float)

    def test_all_functions_accept_numpy(self, simple_series: pd.Series) -> None:
        """All functions should accept a numpy array."""
        data = simple_series.to_numpy()
        assert isinstance(rolling_zscore(data, window=5), pd.Series)
        assert isinstance(ewma(data, span=5), pd.Series)
        assert isinstance(rolling_variance(data, window=5), pd.Series)
        assert isinstance(rolling_quantile(data, window=5), pd.Series)
        assert isinstance(skewness(data), float)
        assert isinstance(kurtosis(data), float)
        assert isinstance(mean_absolute_deviation(data), float)
        assert isinstance(entropy(data), float)
        assert isinstance(autocorrelation(data, lag=1), float)


class TestInformationTheory:
    """Regression tests for the information theory helpers."""

    def test_rolling_entropy_accepts_numpy_array(self) -> None:
        """rolling_entropy should work for ndarray inputs without attribute errors."""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = rolling_entropy(data, window=5, bins=10)
        assert isinstance(result.value, pd.Series)
        assert result.value.notna().any()
