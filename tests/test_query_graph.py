"""Dependency traversal and query source ordering without compiling JAX programs."""

import pytest

from flatppl import flatppl

SOURCE = """
z = elementof(reals)
a = elementof(posreals)
unused = elementof(reals)
left = z + a
right = 2.0 * z
joined = left + right
tail = joined + a
"""


@pytest.mark.parametrize(
    ("name", "upstream", "downstream"),
    [
        ("z", (), ("left", "right", "joined", "tail")),
        ("a", (), ("left", "joined", "tail")),
        ("joined", ("z", "a", "left", "right"), ("tail",)),
        ("tail", ("z", "a", "left", "right", "joined"), ()),
        ("unused", (), ()),
    ],
)
def test_closures_preserve_source_order_and_exclude_the_start(
    name: str, upstream: tuple[str, ...], downstream: tuple[str, ...]
) -> None:
    module = flatppl(SOURCE)
    assert module.upstream(name) == upstream
    assert module.downstream(name) == downstream
    with pytest.raises(KeyError):
        module.upstream("absent")
    with pytest.raises(KeyError):
        module.downstream("absent")


@pytest.mark.parametrize("layout", ["record", "flat"])
def test_queries_keep_aliases_and_parameters_in_source_order(layout: str) -> None:
    module = flatppl(SOURCE)
    query = module.query(
        {"first": "tail + a", "second": "right + z"},
        layout=layout,  # pyright: ignore[reportArgumentType]
    )
    aliases = [line for line in query.source.splitlines() if " = _model." in line]
    assert aliases == [
        "z = _model.z",
        "a = _model.a",
        "right = _model.right",
        "tail = _model.tail",
    ]
    assert query.source.endswith(
        "outputs = record(first = tail + a, second = right + z)\n"
    )
    assert "unused" not in query.source
    if layout == "record":
        assert query.source.startswith(
            "point = elementof(cartprod(z = reals, a = posreals))\n"
        )
    else:
        assert query.source.startswith(
            "theta = elementof(cartprod(cartpow(reals, 1), cartpow(posreals, 1)))\n"
        )


def test_explicit_external_inputs_are_not_redeclared_as_aliases() -> None:
    module = flatppl("z = elementof(reals)\ndata = external(reals)\ny = z + data")
    query = module.query({"result": "data + y"}, inputs=["data", "z"])
    assert "data = external(reals)" in query.source
    assert "data = _model.data" not in query.source
    assert "y = _model.y" in query.source
    assert "inputs = (point, data)" in query.source
