"""Sphinx configuration. Autodoc and the example gallery import the installed package."""

import importlib.metadata
import os
import re
import sys
from pathlib import Path

from docutils.nodes import Element, TextElement, reference
from sphinx.addnodes import pending_xref
from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment
from sphinx.ext import intersphinx
from sphinx.util import logging
from sphinx_gallery.sorting import ExplicitOrder

sys.path.insert(0, str(Path(__file__).parent))

# XLA 1063956524 raised this threshold from 1024 to 1e9. XLA:CPU then compiles
# a large while loop as one function, which triples the compile time of the
# Belle II fit. jax.jit compiler_options cannot set it. See
# https://github.com/openxla/xla/issues/52122.
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "")
    + " --xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=1024"
).strip()

project = "FlatPPL for Python"
release = importlib.metadata.version("flatppl")
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.doctest",
    "sphinx_gallery.gen_gallery",
]
exclude_patterns = ["_build"]
nitpicky = True
# Napoleon writes typing.Any and typing.Literal unqualified in attribute types.
nitpick_ignore = [("py:class", "Any"), ("py:class", "Literal")]
# NumPy's inventory has no entries for the array alias and scalar types that
# resolved annotations name.
nitpick_ignore += [
    ("py:class", "numpy._typing._array.NDArray"),
    ("py:class", "numpy._typing._array_like.NDArray"),
    ("py:class", "numpy.float64"),
    ("py:class", "numpy.bool"),
]
myst_heading_anchors = 3
html_theme = "furo"
html_favicon = "_static/favicon.ico"
html_logo = "_static/logo.svg"
html_static_path = ["_static"]
html_css_files = ["brand.css"]
html_title = project
html_baseurl = "https://flatppl.org/flatppl-python/"
html_show_sourcelink = False
html_show_copyright = False


def _colours(css: str) -> dict[str, str]:
    """Pass the shared colours to Furo's light, dark and automatic modes."""
    return dict(re.findall(r"--(fp-[\w-]+):\s*(#[\da-fA-F]+);", css))


_theme = Path(
    os.environ.get(
        "FLATPPL_THEME_DIR", Path(__file__).resolve().parents[2] / "flatppl-theme"
    )
)
if "FLATPPL_THEME_DIR" in os.environ or (_theme / "tokens.css").is_file():
    html_css_files.append("colours.css")
    _light, _dark = (
        (_theme / "tokens.css")
        .read_text(encoding="utf-8")
        .split(':root[data-theme="dark"]')
    )
    html_theme_options = {
        "light_css_variables": _colours(_light),
        "dark_css_variables": _colours(_dark),
    }

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"
# Names the package imports only for type checking.
autodoc_type_aliases = {
    "CompiledFunction": "flatppl.CompiledFunction",
    "ModelAnalysis": "flatppl.ModelAnalysis",
    # Sphinx evaluates overload return aliases twice. Keep these unqualified:
    # _api.flatppl is the source constructor, not the package namespace.
    "TransformedFunction": "TransformedFunction",
    "NormalTransformedFunction": "NormalTransformedFunction",
    "NormalCoordinatesFunction": "NormalCoordinatesFunction",
    "_TransformedResult": "flatppl.TransformedFunction | flatppl.NormalTransformedFunction | flatppl.NormalCoordinatesFunction",
    "IncrementalScore": "flatppl.IncrementalScore",
    "CompiledIncrementalScore": "flatppl.CompiledIncrementalScore",
    "ScoreExecutor": "flatppl.ScoreExecutor",
    "CoordinateFunction": "flatppl.CoordinateFunction",
    "DTypeLike": "jax.typing.DTypeLike",
    "FormulaView": "flatppl.formula.FormulaView",
    "LogDensity": "flatppl.inference.LogDensity",
}
napoleon_numpy_docstring = False
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "jax": ("https://docs.jax.dev/en/latest", None),
}

# The corpus example reads models from a flatppl-examples checkout.
examples_dir = os.environ.get("FLATPPL_EXAMPLES_DIR")
sphinx_gallery_conf = {
    "examples_dirs": ["../examples"],
    "gallery_dirs": ["examples"],
    "filename_pattern": r"\.py$" if examples_dir else r"/(?!corpus)[^/]+\.py$",
    "reset_argv": "_gallery.reset_argv",
    "reset_modules": ("_gallery.enforce_budget",),
    "reset_modules_order": "both",
    "image_scrapers": ("matplotlib",),
    "min_reported_time": 0,
    "within_subsection_order": ExplicitOrder(
        [
            "nuts.py",
            "blackjax_nuts_vi.py",
            "numpyro_nuts.py",
            "optax_fit.py",
            "arviz_diagnostics.py",
            "nutpie_nuts.py",
            "optimistix_fit.py",
            "iminuit_errors.py",
            "formula.py",
            "regression_workflow.py",
            "belle2.py",
            "amplitude_fit.py",
            "regression.py",
            "zip_map.py",
            "uproot_hist.py",
            "cabinetry_discovery.py",
            "jax_export.py",
            "gpu_toys.py",
            "query.py",
            "inspection.py",
            "corpus.py",
        ]
    ),
}

# The package creates these objects, so their constructors stay out of the reference.
_NO_SIGNATURE = {
    "flatppl.Binding",
    "flatppl.CompilationError",
    "flatppl.Module",
    "flatppl.CompiledFunction",
    "flatppl.TransformedFunction",
    "flatppl.ModelAnalysis",
    "flatppl.AnalysisTerm",
    "flatppl.NormalCoordinate",
    "flatppl.PosteriorUpdate",
    "flatppl.ReductionDecision",
    "flatppl.GroupPartition",
    "flatppl.NormalTransformedFunction",
    "flatppl.NormalCoordinatesFunction",
    "flatppl.CoordinateFunction",
    "flatppl.IncrementalScore",
    "flatppl.CompiledIncrementalScore",
    "flatppl.ScoreExecutor",
    "flatppl.Parameter",
    "flatppl.pyhf.Channel",
    "flatppl.pyhf.ParameterSlice",
    "flatppl.pyhf.PyhfView",
    "flatppl.formula.FormulaView",
    "flatppl.inference.LogDensity",
    "flatppl.inference.FlatLogDensity",
}


def _hide_constructor(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: object,
    signature: str | None,
    return_annotation: str | None,
) -> tuple[str, str | None] | None:
    if what == "class" and name in _NO_SIGNATURE:
        return "", None
    return None


def _link_type_aliases(
    app: Sphinx, env: BuildEnvironment, node: pending_xref, contnode: TextElement
) -> reference | Element | None:
    # Annotations link as classes, but JAX documents its type aliases as data.
    if node.get("refdomain") != "py" or node.get("reftype") != "class":
        return None
    node["reftype"] = "data"
    return intersphinx.missing_reference(app, env, node, contnode)


def _require_examples(app: Sphinx) -> None:
    executes = str(app.config.plot_gallery).lower() not in ("0", "false")
    if executes and not examples_dir:
        logging.getLogger(__name__).warning(
            "FLATPPL_EXAMPLES_DIR is unset, so the corpus example does not run"
        )


def setup(app: Sphinx) -> None:
    """Register the reference and gallery hooks."""
    app.connect("autodoc-process-signature", _hide_constructor)
    app.connect("builder-inited", _require_examples)
    app.connect("missing-reference", _link_type_aliases)
