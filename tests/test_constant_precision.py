"""NumPy constants cross the native boundary in the supported host precision."""

import json
from typing import Any

import numpy as np
import pytest

from flatppl import flatppl
from flatppl._constants import constant


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.longdouble])
@pytest.mark.parametrize("shape", [(), (2,), (2, 1)])
def test_real_numpy_constants_bind_with_scalar_and_array_precision(
    dtype: type[np.floating[Any]], shape: tuple[int, ...]
) -> None:
    value = np.full(shape, 1.25, dtype=dtype)
    domain = "reals" if not shape else f"cartpow(reals, {list(shape)})"
    module = flatppl(f"x = external({domain})")
    candidates = (value, value[()]) if not shape else (value,)
    for candidate in candidates:
        packed = constant(candidate)
        json.dumps(packed, allow_nan=False)
        expected_kind = "real32" if dtype is np.float32 else "real"
        if not shape:
            assert packed == {"kind": expected_kind, "value": 1.25}
        else:
            assert packed == {
                "kind": "array",
                "value": {
                    "dtype": expected_kind,
                    "shape": list(shape),
                    "data": [1.25] * value.size,
                },
            }
        np.testing.assert_array_equal(module.set(x=candidate).constant("x"), value)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128, np.clongdouble])
@pytest.mark.parametrize("shape", [(), (2,), (2, 1)])
def test_complex_numpy_constants_bind_without_recursion_or_json_errors(
    dtype: type[np.complexfloating[Any, Any]], shape: tuple[int, ...]
) -> None:
    value = np.full(shape, 1.25 + 2.5j, dtype=dtype)
    domain = "complexes" if not shape else f"cartpow(complexes, {list(shape)})"
    module = flatppl(f"z = external({domain})")
    candidates = (value, value[()]) if not shape else (value,)
    for candidate in candidates:
        json.dumps(constant(candidate), allow_nan=False)
        np.testing.assert_array_equal(module.set(z=candidate).constant("z"), value)


def test_extended_constants_keep_infinities_and_reject_nan() -> None:
    real = np.longdouble("inf")
    imaginary = np.clongdouble(complex(1.0, -float("inf")))
    assert constant(real) == {"kind": "real", "value": "inf"}
    assert constant(imaginary) == {"kind": "complex", "value": (1.0, "-inf")}
    module = flatppl("x = external(reals)")
    with pytest.raises(ValueError, match="Out of range float values"):
        module.set(x=np.longdouble("nan"))
