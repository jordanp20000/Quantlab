"""Math engine package for QuantLab.

This package provides a comprehensive mathematical framework for
quantitative finance analysis, including descriptive statistics,
linear algebra, optimization, probability models, stochastic processes,
information theory, spectral analysis, hypothesis testing, fractal
analysis, and mathematical utilities.

All mathematical modules return standardized :class:`MathResult` objects
that include the computed value(s), interpretation, assumptions,
warnings, and optional visualization recommendations.

Typical usage::

    from math_engine import MathEngine

    engine = MathEngine(df)
    result = engine.run()
    print(engine.summary())
"""

from .math_engine import MathEngine
from .result import MathResult

__all__ = [
    "MathEngine",
    "MathResult",
]
