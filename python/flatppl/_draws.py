"""Store each draw trace contiguously in a compressed SafeTensors block."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from safetensors.numpy import load, save

type Array = npt.NDArray[Any]
type Block = dict[str, Any]
MAX_BYTES = 256 * 1024**2


def _capacity(n: int, size: int = 0) -> int:
    # Very wide, short arrays would otherwise exceed the ZIP entry limit.
    return max(1, min(max(64, (size + 2047) // 2048), (16 * 1024**2) // (8 * n)))


def _tiles(dims: tuple[int, ...], n: int) -> Iterator[tuple[int, ...]]:
    """Keep the largest complete inner slice that fits in each block."""
    size = math.prod(dims)
    cap = _capacity(n, size)
    if size <= cap:
        yield dims
        return
    axis = 0
    while math.prod(dims[axis + 1 :]) > cap:
        axis += 1
    step = cap // math.prod(dims[axis + 1 :])
    for _ in range(math.prod(dims[:axis])):
        for start in range(0, dims[axis], step):
            yield (1,) * axis + (min(step, dims[axis] - start),) + dims[axis + 1 :]


def pack(
    values: dict[str, Array],
    fields: int,
    n: int,
    prefix: str,
    members: dict[str, bytes],
) -> list[Block]:
    """Keep small runs together and index the shapes of wide tensor slices."""
    cap = _capacity(n)
    wide = sum(a.size // n for a in list(values.values())[:fields]) > cap
    blocks: list[Block] = []
    batch: dict[str, Array] = {}
    codec = pa.Codec("zstd", compression_level=3)

    def flush() -> None:
        if not batch:
            return
        data = save(batch)
        blocks.append(
            dict(
                size=len(data), shapes={k: list(v.shape[:-1]) for k, v in batch.items()}
            )
        )
        members[f"{prefix}/{len(blocks)}.safetensors.zst"] = codec.compress(
            data, asbytes=True
        )
        batch.clear()

    for index, (key, array) in enumerate(values.items()):
        if wide and index == fields:
            flush()
        traces = array.reshape(n, -1).T
        start = 0
        for dims in _tiles(array.shape[1:], n):
            end = start + math.prod(dims)
            if (
                key in batch
                or sum(a.size for a in batch.values()) + (end - start) * n > cap * n
            ):
                flush()
            batch[key] = np.ascontiguousarray(traces[start:end].reshape((*dims, n)))
            start = end
    flush()
    return blocks


def shape(dims: list[int]) -> tuple[int, ...]:
    """Reject invalid axes before constructing a view."""
    if any(type(d) is not int or d < 0 for d in dims):
        raise ValueError("invalid draw shape")
    return tuple(dims)


def unpack(data: bytes, block: Block, n: int) -> dict[str, Array]:
    """Decode one bounded frame and compare its header with the run index."""
    size = block["size"]
    if type(size) is not int or not 8 <= size <= MAX_BYTES:
        raise ValueError("invalid draw block size")
    raw = pa.decompress(data, decompressed_size=size, codec="zstd", asbytes=True)
    tensors = load(raw)
    if tensors.keys() != block["shapes"].keys():
        raise ValueError("draw block keys do not match index")
    for key, a in tensors.items():
        if a.shape != (*shape(block["shapes"][key]), n) or a.dtype not in (
            np.dtype(np.float64),
            np.dtype(np.int32),
        ):
            raise ValueError(f"invalid draw tensor {key}")
    return tensors


def shapes(layout: Block) -> dict[str, tuple[int, ...]]:
    """Index the original shapes before any block splits."""
    if "fields" in layout or "elems" in layout:
        children = layout["fields"].values() if "fields" in layout else layout["elems"]
        return {key: dims for item in children for key, dims in shapes(item).items()}
    dims = shape(layout["dims"])
    return {layout[k]: dims for k in ("tensor", "imaginary") if k in layout}


def check_tiles(result: Block) -> None:
    """Check all declared slices against the layout without opening the data."""
    n = result["rows"]
    if type(n) is not int or n < 1:
        raise ValueError("invalid draw count")
    shapes_by_key = shapes(result["layout"])
    tiles = {key: _tiles(dims, n) for key, dims in shapes_by_key.items()}
    for block in result["blocks"]:
        for key, dims in block["shapes"].items():
            if key not in tiles:
                tiles[key] = _tiles((), n)
            if next(tiles[key], None) != shape(dims):
                raise ValueError(f"wrong draw shape for {key}")
    if any(next(pieces, None) is not None for pieces in tiles.values()):
        raise ValueError("incomplete draw tensor")


def arrays(result: Block, prefix: str, members: dict[str, bytes]) -> dict[str, Array]:
    """Join contiguous pieces before restoring each model axis in the caller."""
    n = result["rows"]
    parts: dict[str, list[Array]] = {}
    for i, block in enumerate(result["blocks"], 1):
        tensors = unpack(members.pop(f"{prefix}/{i}.safetensors.zst"), block, n)
        for key, a in tensors.items():
            parts.setdefault(key, []).append(a)
    out: dict[str, Array] = {}
    for key, pieces in parts.items():
        if len(pieces) == 1:
            out[key] = np.moveaxis(pieces[0], -1, 0)
        else:
            if any(a.dtype != np.float64 or a.ndim < 2 for a in pieces):
                raise ValueError("invalid split tensor")
            out[key] = np.concatenate([a.reshape(-1, n) for a in pieces]).T
    return out
