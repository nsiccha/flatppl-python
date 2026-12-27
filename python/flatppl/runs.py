"""Exchange model sources and original sampler draws with FlatPPL viewers."""

from __future__ import annotations

import hashlib
import io
import json
import math
import operator
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from . import _draws
from ._api import Context, Module

type Array = npt.NDArray[Any]
type Object = dict[str, Any]
_SAFE_INT = (1 << 53) - 1


def _metadata(value: Any, *, diagnostic: bool = False) -> Any:
    """JSON readers in the browser use binary64 for numbers."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = cast(Any, value.item())
    if isinstance(value, dict):
        return {
            key: _metadata(v, diagnostic=diagnostic)
            for key, v in cast(Object, value).items()
        }
    if isinstance(value, list | tuple):
        return [_metadata(v, diagnostic=diagnostic) for v in cast(list[Any], value)]
    if isinstance(value, int) and abs(value) > _SAFE_INT:
        return str(value)
    if diagnostic and isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _seed(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value):
        return int(value)
    if type(value) is int or isinstance(value, np.integer):
        return int(cast(Any, value))
    raise ValueError("expected an integer seed")


def _path(name: str) -> str:
    if (
        re.match(r"^[A-Za-z]:", name)
        or "\\" in name
        or "\x00" in name
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ValueError(f"invalid member name {name!r}")
    return name


def _entry(name: str) -> str:
    if "/" in _path(name) or not name.lower().endswith(".flatppl"):
        raise ValueError("the model entry must be a .flatppl filename")
    return name


def _normalise(logs: npt.ArrayLike) -> Array:
    x = np.asarray(logs, dtype=np.float64)
    if not x.size or not np.isfinite(np.max(x)):
        raise ValueError("expected finite log weights or -inf and some positive mass")
    w = np.exp(x - np.max(x))
    return w / w.sum()


@dataclass
class Fit:
    """One target and its optional constrained draws, with draw index first.

    Supply relative imports and data as bytes in `files`. Use a mapping for
    a record, a tuple for a product and an array for a scalar or tensor.
    Both `chain` and `draw` contain one integer identifier per row.
    """

    source: str
    target: str
    draws: Any = None
    label: str = ""
    method: str = ""
    settings: Object = field(default_factory=dict[str, Any])
    seed: int | None = None
    diagnostics: Object = field(default_factory=dict[str, Any])
    log_weights: npt.ArrayLike | None = None
    chain: npt.ArrayLike | None = None
    draw: npt.ArrayLike | None = None
    files: dict[str, bytes] = field(default_factory=dict[str, bytes])
    file: str = "main.flatppl"
    producer: str = "flatppl-python"
    commit: str | None = None
    prior: Object | None = None
    log_total_mass: float | None = None
    id: int | None = None
    slot: int | None = None
    role: str = "auto"
    provenance: Object = field(default_factory=dict[str, Any])
    _original_weights: tuple[Array, Array] | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )

    @classmethod
    def from_module(
        cls, module: Module, target: str, draws: Any = None, **options: Any
    ) -> Fit:
        """Capture a module and all inputs it references, including bound values."""
        with ZipFile(io.BytesIO(module.pack())) as archive:
            source = archive.read("main.flatppl").decode()
            files = {
                entry.filename: archive.read(entry)
                for entry in archive.infolist()
                if not entry.is_dir() and entry.filename != "main.flatppl"
            }
        provenance = dict(options.pop("provenance", {}))
        engine = {"name": "flatppl-python"}
        try:
            engine["version"] = version("flatppl")
        except PackageNotFoundError:
            pass
        provenance.setdefault("engine", engine)
        return cls(source, target, draws, files=files, provenance=provenance, **options)

    @property
    def weights(self) -> Array | None:
        """Return normalised weights, or None for equally weighted draws."""
        if self.log_weights is None:
            return None
        # Another runtime can round exp and the sum differently. Keep its
        # original bits until the caller edits the corresponding log weights.
        if self._original_weights is not None:
            original, weights = self._original_weights
            if np.array_equal(self.log_weights, original):
                return weights.copy()
        return _normalise(self.log_weights)

    def module(self) -> Module:
        """Load the saved sources and inputs in an independent context."""
        bundle = io.BytesIO()
        with ZipFile(bundle, "w") as archive:
            entry = _entry(self.file)
            prefix = ""
            if entry != "main.flatppl":
                # The in-memory bundle loader follows ZIP links relative to
                # their destination. Preserve a sibling named main.flatppl.
                prefix = "model/"
                link = ZipInfo("main.flatppl")
                link.create_system = 3
                link.external_attr = 0o120777 << 16
                archive.writestr(link, prefix + entry)
            archive.writestr(prefix + entry, self.source)
            for name, data in self.files.items():
                if name == entry:
                    raise ValueError(f"duplicate entry {name}")
                archive.writestr(prefix + _path(name), data)
        return Context().load_bundle(self.file + ".zip", bundle.getvalue())


def _check_view(view: Object, count: int) -> None:
    if view.get("kind") not in {"plot", "comparison"} or (
        view["kind"] == "plot" and count != 1
    ):
        raise ValueError("a plot holds one fit, a comparison holds one or more")


@dataclass
class Analysis:
    """A plot or comparison and the independent fits behind it."""

    models: list[Fit]
    view: Object = field(default_factory=dict[str, Any])

    def save(self, path: str | Path, *, include_draws: bool = True) -> None:
        """Write a .flatpplrun.zip. Exclude results to share just the setup."""
        if not self.models:
            raise ValueError("an analysis needs at least one model")
        view = self.view or {"kind": "comparison" if len(self.models) > 1 else "plot"}
        _check_view(view, len(self.models))
        if not include_draws and "settings" in view:
            # Drop cutoffs computed from the omitted draws. Manual choices
            # live separately under each quantity's manual key.
            settings = {
                name: {k: v for k, v in cfg.items() if k not in {"cut", "high"}}
                for name, cfg in view["settings"].items()
            }
            view = {**view, "settings": settings}
        members: dict[str, bytes] = {}
        models: list[Object] = []
        slots: dict[str, int] = {}
        used: set[int] = set()
        next_id = max((f.id or 0 for f in self.models), default=0) + 1
        for fit in self.models:
            # The first owner of a number keeps its view references. New
            # and appended fits cannot take a later entry's reserved ID.
            number = fit.id
            if number is None or number in used:
                number = next_id
                next_id += 1
            if type(number) is not int or not 1 <= number <= _SAFE_INT:
                raise ValueError("invalid model identifier")
            if fit.slot is not None and number == fit.id:
                slots[str(number)] = fit.slot
            used.add(number)
            prefix = f"M{number}/"
            entry = _entry(fit.file)
            members[prefix + "model/" + entry] = fit.source.encode()
            for name, data in fit.files.items():
                if name == entry:
                    raise ValueError(f"duplicate entry {name}")
                members[prefix + "model/" + _path(name)] = data
            role = "prior" if fit.prior is not None and fit.role == "auto" else fit.role
            if role not in {"prior", "posterior", "auto"} or (
                fit.prior is not None and role != "prior"
            ):
                raise ValueError("invalid model role")
            info: Object = dict(
                id=number,
                role=role,
                label=fit.label,
                file=entry,
                target=fit.target,
                method=fit.method or fit.producer,
                producer=fit.producer,
                settings=fit.settings or fit.prior or {},
                provenance=fit.provenance,
                seed=_seed(fit.seed),
                commit=fit.commit,
            )
            if include_draws and fit.draws is not None:
                info["result"] = _encode(fit, prefix + "draws", members)
            models.append(info)
        manifest = {
            "format": "flatppl-analysis",
            "version": 2 if any("result" in m for m in models) else 1,
            "models": models,
            "view": {**view, "slots": slots} if slots else view,
            "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in members.items()},
        }
        payload = json.dumps(
            _metadata(manifest), allow_nan=False, ensure_ascii=False, indent=2
        )
        sizes = {k: len(v) for k, v in members.items()}
        sizes["run.json"] = len(payload.encode())
        _check_size(models, sizes)
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("run.json", payload)
            for key, data in members.items():
                archive.writestr(
                    key,
                    data,
                    compress_type=ZIP_STORED
                    if key.endswith(".safetensors.zst")
                    else ZIP_DEFLATED,
                )


def _chain_rows(chain: Array | None, diagnostics: Object, n: int) -> list[list[int]]:
    if chain is None:
        return [list(range(n))]
    groups: dict[int, list[int]] = {}
    for i, key in enumerate(chain.tolist()):
        groups.setdefault(key, []).append(i)
    stats = diagnostics.get("chainStats")
    if stats and all("chainId" in s for s in stats):
        keys = [s["chainId"] for s in stats]
        if len(keys) != len(groups) or set(keys) != set(groups):
            raise ValueError("chain statistics and draw identifiers disagree")
        return [groups[k] for k in keys]
    return list(groups.values())


def _encode(fit: Fit, prefix: str, members: dict[str, bytes]) -> Object:
    columns: dict[str, Array] = {}

    def add(name: str, values: Array) -> str:
        if (
            values.ndim < 1
            or not len(values)
            or (columns and len(values) != len(next(iter(columns.values()))))
        ):
            raise ValueError("columns must contain the same number of draws")
        while name in columns or name == "__metadata__":
            name = "_" + name
        columns[name] = values
        return name

    def layout(value: Any, path: str) -> Object:
        if isinstance(value, Mapping):
            return {
                "fields": {
                    k: layout(v, f"{path}.{k}" if path else k)
                    for k, v in cast(Mapping[str, Any], value).items()
                }
            }
        if isinstance(value, tuple):
            return {
                "elems": [
                    layout(v, f"{path}[{i}]")
                    for i, v in enumerate(cast(tuple[Any, ...], value), 1)
                ]
            }
        x = np.asarray(value)
        if not x.ndim or x.dtype.kind not in "biufc":
            raise ValueError(f"expected numeric draws for {path or fit.target}")
        if (
            x.dtype.kind in "iu"
            and x.size
            and (int(x.min()) < -_SAFE_INT or int(x.max()) > _SAFE_INT)
        ):
            raise ValueError(
                f"integer draw outside the exact portable range for {path or fit.target}"
            )
        dims = list(x.shape[1:])

        key = path or fit.target
        if np.iscomplexobj(x):
            return {
                "dims": dims,
                "tensor": add(key + ".re", np.asarray(x.real, dtype=np.float64)),
                "imaginary": add(key + ".im", np.asarray(x.imag, dtype=np.float64)),
            }
        return {"dims": dims, "tensor": add(key, np.asarray(x, dtype=np.float64))}

    shape = layout(fit.draws, "")
    if not columns:
        raise ValueError("no numeric draws")
    n = len(next(iter(columns.values())))
    fields = len(columns)
    metadata: Object = {}
    if fit.log_weights is not None:
        if np.ndim(fit.log_weights) != 1:
            raise ValueError("expected one log weight per draw")
        metadata["logWeight"] = add(
            "__log_weight", np.asarray(fit.log_weights, dtype=np.float64)
        )
        weights = fit.weights
        assert weights is not None
        metadata["weight"] = add("__weight", weights)

    def index(name: str, values: npt.ArrayLike) -> None:
        a = np.asarray(values)
        if (
            a.ndim != 1
            or a.dtype.kind not in "iu"
            or not np.array_equal(a, a.astype(np.int32))
        ):
            raise ValueError(f"expected int32 identifiers for {name}")
        metadata[name] = add("__" + name, a.astype(np.int32))

    if fit.chain is not None:
        index("chain", fit.chain)
    if fit.draw is None and fit.chain is not None:
        count: dict[int, int] = {}
        ids = np.empty(n, dtype=np.int32)
        for i, key in enumerate(columns[metadata["chain"]].tolist()):
            count[key] = count.get(key, 0) + 1
            ids[i] = count[key]
        index("draw", ids)
    else:
        index("draw", fit.draw if fit.draw is not None else np.arange(1, n + 1))
    diagnostics = dict(fit.diagnostics)
    stats = diagnostics.pop("samplingStats", None)
    if stats is not None:
        # Store each statistic next to its draw, even for interleaved chains.
        chain = columns[metadata["chain"]] if "chain" in metadata else None
        groups = _chain_rows(chain, diagnostics, n)
        rows: list[Object] = [{} for _ in range(n)]
        for indices, batch in zip(groups, stats, strict=True):
            for i, row in zip(indices, batch, strict=True):
                rows[i] = row
        names: dict[str, str] = {}
        if any(row.keys() != rows[0].keys() for row in rows):
            raise ValueError("inconsistent per-draw statistics")
        for key in rows[0]:
            data = np.asarray([row[key] for row in rows])
            if data.ndim != 1 or data.dtype.kind not in "biuf":
                raise ValueError(f"expected numeric or boolean statistic {key}")
            names[key] = add(
                "__stat." + key,
                data.astype(np.int32 if data.dtype.kind == "b" else np.float64),
            )
        metadata["stats"] = names
    return dict(
        blocks=_draws.pack(columns, fields, n, prefix, members),
        rows=n,
        layout=shape,
        metadata=metadata,
        diagnostics=_metadata(diagnostics, diagnostic=True),
        prior=fit.prior,
        logTotalmass=fit.log_total_mass,
    )


def _decode(
    result: Object, prefix: str, members: dict[str, bytes], legacy: bool
) -> Object:
    n = result["rows"]
    if type(n) is not int or n < 1:
        raise ValueError("invalid draw count")
    if legacy:
        table = pa.ipc.open_stream(members.pop(prefix + ".arrow")).read_all()
        if table.num_rows != n or len(set(table.column_names)) != table.num_columns:
            raise ValueError("invalid draw count or duplicate fields")
        columns: dict[str, Array] = {}
        for key, col in zip(table.column_names, table.columns, strict=True):
            if col.null_count or col.type not in (pa.int32(), pa.float64()):
                raise ValueError(f"invalid draw column {key}")
            columns[key] = col.to_numpy()
    else:
        columns = _draws.arrays(result, prefix, members)

    def take(name: str, integer: bool = False) -> Array:
        column = columns.pop(name, None)
        if (
            column is None
            or column.shape != (n,)
            or column.dtype != (np.int32 if integer else np.float64)
        ):
            raise ValueError(f"missing or invalid column {name}")
        return column

    def read(node: Object) -> Any:
        if "fields" in node:
            return {k: read(v) for k, v in node["fields"].items()}
        if "elems" in node:
            return tuple(read(v) for v in node["elems"])
        dims = _draws.shape(node["dims"])

        def parts(field: str) -> Array:
            if not legacy:
                x = columns.pop(node[field])
                if x.dtype != np.float64 or x.size != n * math.prod(dims):
                    raise ValueError("invalid draw tensor")
                return x.reshape((n, *dims))
            keys = node[field]
            if len(keys) != math.prod(dims):
                raise ValueError("wrong number of components")
            if not dims:
                return take(keys[0])
            if not keys:
                return np.empty((n, *dims))
            return np.column_stack([take(k) for k in keys]).reshape(n, *dims)

        x = parts("columns" if legacy else "tensor")
        if "imaginary" not in node:
            return x
        z = np.empty(x.shape, dtype=np.complex128)
        z.real, z.imag = x, parts("imaginary")
        return z

    values = read(result["layout"])
    meta = result["metadata"]
    logs = take(meta["logWeight"]) if "logWeight" in meta else None
    original_weights = None
    if logs is not None:
        weights = _normalise(logs)
        if "weight" in meta:
            stored = take(meta["weight"])
            if np.any(stored < 0) or not np.allclose(
                stored, weights, rtol=0, atol=1e-10
            ):
                raise ValueError("weights disagree with log weights")
            original_weights = (logs.copy(), stored)
    chain = take(meta["chain"], True) if "chain" in meta else None
    draw = take(meta["draw"], True)
    diagnostics: Object = result.get("diagnostics") or {}
    if "stats" in meta:
        rows: list[Object] = [{} for _ in range(n)]
        for key, name in meta["stats"].items():
            boolean = name in columns and columns[name].dtype == np.int32
            for row, v in zip(rows, take(name, boolean).tolist(), strict=True):
                row[key] = bool(v) if boolean else v
        diagnostics["samplingStats"] = [
            [rows[i] for i in indices] for indices in _chain_rows(chain, diagnostics, n)
        ]
    if columns:
        raise ValueError("unmapped draw column")
    return dict(
        draws=values,
        chain=chain,
        draw=draw,
        log_weights=logs,
        _original_weights=original_weights,
        diagnostics=diagnostics,
        prior=result.get("prior"),
        log_total_mass=result.get("logTotalmass"),
    )


def _check_size(models: list[Object], sizes: dict[str, int]) -> None:
    """Apply the same size limit before saving and when reading draw blocks."""
    total = sum(sizes.values())
    if total > _draws.MAX_BYTES:
        raise ValueError("analysis exceeds 256 MiB uncompressed")
    for entry in models:
        for i, block in enumerate(entry.get("result", {}).get("blocks", []), 1):
            if type(block["size"]) is not int or block["size"] < 8:
                raise ValueError("invalid draw block size")
            total += block["size"] - sizes[f"M{entry['id']}/draws/{i}.safetensors.zst"]
    if total > _draws.MAX_BYTES:
        raise ValueError("analysis exceeds 256 MiB uncompressed")


def _manifest(archive: ZipFile) -> Object:
    names = [e.filename for e in archive.infolist() if not e.is_dir()]
    if len(set(names)) != len(names) or "run.json" not in names:
        raise ValueError("missing run.json or duplicate members")
    if sum(e.file_size for e in archive.infolist()) > _draws.MAX_BYTES:
        raise ValueError("analysis exceeds 256 MiB uncompressed")
    manifest = json.loads(archive.read("run.json"))
    if manifest.get("format") != "flatppl-analysis" or manifest.get("version") not in (
        1,
        2,
    ):
        raise ValueError("unsupported analysis format")
    if manifest["version"] == 2:
        _check_size(
            manifest["models"], {e.filename: e.file_size for e in archive.infolist()}
        )
        for entry in manifest["models"]:
            if "result" in entry:
                _draws.check_tiles(entry["result"])
    hashes = manifest["sha256"]
    if set(names) != {"run.json", *hashes}:
        raise ValueError("missing or unexpected archive members")
    return manifest


def _member(archive: ZipFile, hashes: dict[str, str], name: str) -> bytes:
    data = archive.read(_path(name))
    if hashlib.sha256(data).hexdigest() != hashes[name]:
        raise ValueError(f"changed analysis file {name}")
    return data


def load_trace(
    path: str | Path, tensor: str, *indices: int, model_id: int = 1
) -> Array:
    """Read one trace from a version 2 run using one-based FlatPPL indices.

    Read only the manifest and the block containing the requested component.
    Use the tensor key from the result layout or metadata. Call load() to
    verify every member or open a version 1 analysis.
    """
    with ZipFile(path) as archive:
        manifest = _manifest(archive)
        if manifest["version"] != 2:
            raise ValueError("load_trace requires a version 2 run")
        fits = [m for m in manifest["models"] if m["id"] == model_id]
        if len(fits) != 1 or "result" not in fits[0]:
            raise ValueError("expected one model with draws")
        result = fits[0]["result"]
        dims = _draws.shapes(result["layout"]).get(tensor, ())
        if len(indices) != len(dims):
            raise IndexError("wrong number of tensor indices")
        offset = 0
        for index, size in zip(indices, dims, strict=True):
            i = operator.index(index)
            if not 1 <= i <= size:
                raise IndexError("tensor index out of bounds")
            offset = offset * size + i - 1
        n = result["rows"]
        for i, block in enumerate(result["blocks"], 1):
            if tensor not in block["shapes"]:
                continue
            width = math.prod(_draws.shape(block["shapes"][tensor]))
            if offset < width:
                data = _member(
                    archive,
                    manifest["sha256"],
                    f"M{model_id}/draws/{i}.safetensors.zst",
                )
                values = _draws.unpack(data, block, n)[tensor]
                return values.reshape(width, n)[offset].copy()
            offset -= width
        raise KeyError(tensor)


def load(path: str | Path) -> Analysis:
    """Read an analysis in memory without evaluating the model or extracting files."""
    with ZipFile(path) as archive:
        manifest = _manifest(archive)
        hashes = manifest["sha256"]
        members = {name: _member(archive, hashes, name) for name in hashes}
    fits: list[Fit] = []
    slots = manifest["view"].pop("slots", {})
    ids: set[int] = set()
    for item in manifest["models"]:
        number = item["id"]
        if type(number) is not int or not 1 <= number <= _SAFE_INT or number in ids:
            raise ValueError("invalid model identifier")
        ids.add(number)
        prefix = f"M{number}/model/"
        file = _entry(item["file"])
        source = members.pop(prefix + file).decode()
        files = {
            k.removeprefix(prefix): members.pop(k)
            for k in list(members)
            if k.startswith(prefix)
        }
        samples = (
            _decode(
                item["result"], f"M{number}/draws", members, manifest["version"] == 1
            )
            if "result" in item
            else {}
        )
        fits.append(
            Fit(
                source,
                item["target"],
                file=file,
                files=files,
                method=item["method"],
                label=item.get("label", ""),
                seed=_seed(item.get("seed")),
                settings=item.get("settings", {}),
                commit=item.get("commit"),
                producer=item["producer"],
                id=item["id"],
                slot=slots.get(str(number), (number - 1) % 6),
                role=item.get("role", "auto"),
                provenance=item.get("provenance", {}),
                **samples,
            )
        )
    if not fits or members:
        raise ValueError("empty analysis or unreferenced files")
    view = manifest["view"]
    _check_view(view, len(fits))
    return Analysis(fits, view)
