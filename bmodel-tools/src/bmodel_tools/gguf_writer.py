"""Minimal GGUF v2/v3 reader and writer used by the M0 scaffold.

The implementation is intentionally small and standard-library-only.  It reads
metadata and the tensor directory without touching tensor payloads and writes
the compact tokenizer/metadata artifact with either no tensor directory or
zero-element entries.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

from .errors import GGUFFormatError, NotImplementedInM0

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGUF value type ids.
UINT8 = 0
INT8 = 1
UINT16 = 2
INT16 = 3
UINT32 = 4
INT32 = 5
FLOAT32 = 6
BOOL = 7
STRING = 8
ARRAY = 9
UINT64 = 10
INT64 = 11
FLOAT64 = 12

# GGML tensor type ids are a separate namespace from GGUF metadata value types.
# Only a few common ids are named here; GGML_TYPE_TRAITS covers the full table.
GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q8_0 = 8
GGML_BF16 = 30

_SCALAR_FORMATS: dict[int, str] = {
    UINT8: "<B",
    INT8: "<b",
    UINT16: "<H",
    INT16: "<h",
    UINT32: "<I",
    INT32: "<i",
    FLOAT32: "<f",
    BOOL: "<?",
    UINT64: "<Q",
    INT64: "<q",
    FLOAT64: "<d",
}

# type id -> (elements per block, bytes per block), following ggml's type traits.
GGML_TYPE_TRAITS: dict[int, tuple[int, int]] = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    9: (32, 36),  # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (256, 58),  # IQ4_NL
    21: (256, 82),  # IQ3_S
    22: (256, 102),  # IQ2_S
    23: (256, 50),  # IQ4_XS
    24: (1, 1),  # I8
    25: (1, 2),  # I16
    26: (1, 4),  # I32
    27: (1, 8),  # I64
    28: (1, 8),  # F64
    29: (256, 34),  # IQ1_M
    30: (1, 2),  # BF16
    31: (256, 34),  # Q4_0_4_4
    32: (256, 34),  # Q4_0_4_8
    33: (256, 34),  # Q4_0_8_8
    34: (256, 50),  # TQ1_0
    35: (256, 66),  # TQ2_0
    36: (256, 58),  # IQ4_NL_4_4
    37: (256, 58),  # IQ4_NL_4_8
    38: (256, 58),  # IQ4_NL_8_8
}


@dataclass(frozen=True)
class GGUFArray:
    element_type: int
    values: tuple[Any, ...]

    def native(self) -> list[Any]:
        return [value.native() if isinstance(value, GGUFArray) else value for value in self.values]


@dataclass(frozen=True)
class GGUFKeyValue:
    key: str
    type_id: int
    value: Any

    def native(self) -> Any:
        if isinstance(self.value, GGUFArray):
            return self.value.native()
        return self.value


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int = 0

    @property
    def elements(self) -> int:
        return math.prod(self.dims)

    @property
    def derived_bytes(self) -> int:
        return derived_tensor_bytes(self.dims, self.type_id)


@dataclass(frozen=True)
class GGUFDocument:
    path: Path
    version: int
    tensor_count: int
    kv: tuple[GGUFKeyValue, ...]
    tensors: tuple[GGUFTensorInfo, ...]
    data_start: int
    file_size: int

    @property
    def n_tensors(self) -> int:
        return self.tensor_count

    @property
    def metadata(self) -> dict[str, Any]:
        return {record.key: record.native() for record in self.kv}


def derived_tensor_bytes(dims: Sequence[int], type_id: int) -> int:
    elements = math.prod(int(dim) for dim in dims)
    if elements == 0:
        return 0
    if type_id not in GGML_TYPE_TRAITS:
        raise GGUFFormatError(f"unknown GGML tensor type {type_id}")
    block_elements, block_bytes = GGML_TYPE_TRAITS[type_id]
    if elements % block_elements != 0:
        raise GGUFFormatError(
            f"tensor with {elements} elements is not a multiple of type {type_id}'s "
            f"block size {block_elements}"
        )
    return (elements // block_elements) * block_bytes


def _align(value: int, alignment: int = GGUF_ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def _read_exact(handle: BinaryIO, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise GGUFFormatError("unexpected end of GGUF file")
    return data


def _read_u32(handle: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(handle, 4))[0]


def _read_u64(handle: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(handle, 8))[0]


def _read_string(handle: BinaryIO) -> str:
    length = _read_u64(handle)
    if length > 1 << 32:
        raise GGUFFormatError(f"GGUF string length is implausible: {length}")
    raw = _read_exact(handle, length)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace")


def _read_value(handle: BinaryIO, type_id: int) -> Any:
    if type_id == STRING:
        return _read_string(handle)
    if type_id == ARRAY:
        element_type = _read_u32(handle)
        count = _read_u64(handle)
        if count > 100_000_000:
            raise GGUFFormatError(f"GGUF array is implausibly large: {count}")
        values = tuple(_read_value(handle, element_type) for _ in range(count))
        return GGUFArray(element_type, values)
    fmt = _SCALAR_FORMATS.get(type_id)
    if fmt is None:
        raise GGUFFormatError(f"unknown GGUF value type {type_id}")
    size = struct.calcsize(fmt)
    return struct.unpack(fmt, _read_exact(handle, size))[0]


def _write_exact(handle: BinaryIO, data: bytes) -> None:
    handle.write(data)


def _write_u32(handle: BinaryIO, value: int) -> None:
    _write_exact(handle, struct.pack("<I", int(value)))


def _write_u64(handle: BinaryIO, value: int) -> None:
    _write_exact(handle, struct.pack("<Q", int(value)))


def _write_string(handle: BinaryIO, value: str) -> None:
    encoded = value.encode("utf-8")
    _write_u64(handle, len(encoded))
    _write_exact(handle, encoded)


def _infer_array_element_type(values: Sequence[Any]) -> int:
    if not values:
        return INT32
    sample = values[0]
    if isinstance(sample, bool):
        return BOOL
    if isinstance(sample, int):
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            if all(0 <= item <= 0xFFFFFFFF for item in values):
                return UINT32
            if all(-0x80000000 <= item <= 0x7FFFFFFF for item in values):
                return INT32
            return INT64
        return INT32
    if isinstance(sample, float):
        return FLOAT32
    if isinstance(sample, str):
        return STRING
    raise GGUFFormatError(f"cannot infer GGUF array type for {sample!r}")


def _write_value(handle: BinaryIO, type_id: int, value: Any) -> None:
    if type_id == STRING:
        _write_string(handle, str(value))
        return
    if type_id == ARRAY:
        if isinstance(value, GGUFArray):
            element_type = value.element_type
            values = value.values
        else:
            values = tuple(value)
            element_type = _infer_array_element_type(values)
        _write_u32(handle, element_type)
        _write_u64(handle, len(values))
        for item in values:
            _write_value(handle, element_type, item)
        return
    fmt = _SCALAR_FORMATS.get(type_id)
    if fmt is None:
        raise GGUFFormatError(f"unknown GGUF value type {type_id}")
    _write_exact(handle, struct.pack(fmt, value))


def read_gguf(path: Path | str, *, read_tensors: bool = True) -> GGUFDocument:
    path = Path(path)
    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            magic = _read_u32(handle)
            if magic != GGUF_MAGIC:
                raise GGUFFormatError(f"{path} is not a GGUF file (bad magic)")
            version = _read_u32(handle)
            if version not in (2, 3):
                raise GGUFFormatError(f"unsupported GGUF version {version} in {path}")
            tensor_count = _read_u64(handle)
            kv_count = _read_u64(handle)
            if kv_count > 10_000_000:
                raise GGUFFormatError(f"implausible GGUF metadata count {kv_count}")

            kv: list[GGUFKeyValue] = []
            for _ in range(kv_count):
                key = _read_string(handle)
                type_id = _read_u32(handle)
                kv.append(
                    GGUFKeyValue(key=key, type_id=type_id, value=_read_value(handle, type_id))
                )

            tensors: list[GGUFTensorInfo] = []
            if read_tensors:
                for _ in range(tensor_count):
                    name = _read_string(handle)
                    n_dims = _read_u32(handle)
                    if n_dims > 64:
                        raise GGUFFormatError(f"implausible tensor rank {n_dims}")
                    dims = tuple(_read_u64(handle) for _ in range(n_dims))
                    type_id = _read_u32(handle)
                    offset = _read_u64(handle)
                    tensors.append(
                        GGUFTensorInfo(
                            name=name,
                            dims=dims,
                            type_id=type_id,
                            offset=offset,
                        )
                    )
            data_start = handle.tell()
    except FileNotFoundError as exc:
        raise GGUFFormatError(f"GGUF file does not exist: {path}") from exc
    except OSError as exc:
        raise GGUFFormatError(f"cannot read GGUF file {path}: {exc}") from exc

    return GGUFDocument(
        path=path,
        version=version,
        tensor_count=int(tensor_count),
        kv=tuple(kv),
        tensors=tuple(tensors),
        data_start=data_start,
        file_size=file_size,
    )


def write_gguf(
    path: Path | str,
    kv: Iterable[GGUFKeyValue],
    tensors: Iterable[GGUFTensorInfo] = (),
    payloads: dict[str, bytes] | None = None,
    *,
    version: int = GGUF_VERSION,
) -> GGUFDocument:
    """Write a GGUF file, refusing real-shape tensors without payloads."""

    path = Path(path)
    records = tuple(kv)
    tensor_specs = tuple(tensors)
    payload_map = dict(payloads or {})

    # Validate before opening, so a rejected request leaves no partial file.
    for tensor in tensor_specs:
        derived = tensor.derived_bytes
        payload = payload_map.get(tensor.name)
        if derived > 0 and payload is None:
            raise GGUFFormatError(
                f"tensor {tensor.name!r} has non-zero derived size {derived} but no payload"
            )
        if payload is not None and len(payload) != derived:
            raise GGUFFormatError(
                f"tensor {tensor.name!r} payload is {len(payload)} bytes, " f"expected {derived}"
            )

    offsets: list[int] = []
    current = 0
    for tensor in tensor_specs:
        current = _align(current)
        offsets.append(current)
        current += tensor.derived_bytes

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        _write_u32(handle, GGUF_MAGIC)
        _write_u32(handle, version)
        _write_u64(handle, len(tensor_specs))
        _write_u64(handle, len(records))
        for record in records:
            _write_string(handle, record.key)
            _write_u32(handle, record.type_id)
            _write_value(handle, record.type_id, record.value)

        written_tensors: list[GGUFTensorInfo] = []
        for tensor, offset in zip(tensor_specs, offsets, strict=False):
            _write_string(handle, tensor.name)
            _write_u32(handle, len(tensor.dims))
            for dim in tensor.dims:
                _write_u64(handle, dim)
            _write_u32(handle, tensor.type_id)
            _write_u64(handle, offset)
            written_tensors.append(replace(tensor, offset=offset))

        if tensor_specs and any(tensor.derived_bytes > 0 for tensor in tensor_specs):
            pad = _align(handle.tell()) - handle.tell()
            if pad:
                _write_exact(handle, b"\0" * pad)
        data_start = handle.tell()

        for tensor, offset in zip(written_tensors, offsets, strict=False):
            payload = payload_map.get(tensor.name, b"")
            if offset:
                # The file cursor is already at data_start for the first tensor;
                # pad between tensors when alignment introduced gaps.
                relative = handle.tell() - data_start
                if relative < offset:
                    _write_exact(handle, b"\0" * (offset - relative))
            _write_exact(handle, payload)

        file_size = handle.tell()

    return GGUFDocument(
        path=path,
        version=version,
        tensor_count=len(tensor_specs),
        kv=records,
        tensors=tuple(written_tensors),
        data_start=data_start,
        file_size=file_size,
    )


def _zero_element_tensor(tensor: GGUFTensorInfo) -> GGUFTensorInfo:
    if tensor.dims:
        dims = (0,) + tuple(tensor.dims[1:])
    else:
        dims = (0,)
    return GGUFTensorInfo(name=tensor.name, dims=dims, type_id=tensor.type_id, offset=0)


def write_compact_gguf(
    source: Path | str,
    destination: Path | str,
    *,
    tensor_mode: str = "omit",
) -> GGUFDocument:
    """Copy GGUF metadata/tokenizer records without copying tensor payloads.

    ``tensor_mode='omit'`` writes ``n_tensors = 0``.  ``tensor_mode='zero'``
    writes zero-element directory entries whose derived byte count is zero.
    """

    if tensor_mode not in {"omit", "zero"}:
        raise GGUFFormatError(
            f"unsupported compact tensor mode {tensor_mode!r}; expected 'omit' or 'zero'"
        )
    document = read_gguf(source, read_tensors=True)
    if tensor_mode == "omit":
        tensors: tuple[GGUFTensorInfo, ...] = ()
    else:
        tensors = tuple(_zero_element_tensor(tensor) for tensor in document.tensors)
    return write_gguf(destination, document.kv, tensors=tensors)


def synthesize_hf_tokenizer_gguf(
    source_directory: Path | str,
    destination: Path | str,
    *,
    model_info: Any = None,
) -> None:
    """M0 stub for HF tokenizer synthesis; intentionally writes nothing."""

    del source_directory, destination, model_info
    raise NotImplementedInM0(
        "HF tokenizer GGUF synthesis lands in M1; M0 supports compact copies from "
        "GGUF sources only and did not write an artifact"
    )


# Small constructors keep fixtures and callers explicit about GGUF value types.
def uint32(key: str, value: int) -> GGUFKeyValue:
    return GGUFKeyValue(key, UINT32, value)


def int32(key: str, value: int) -> GGUFKeyValue:
    return GGUFKeyValue(key, INT32, value)


def float32(key: str, value: float) -> GGUFKeyValue:
    return GGUFKeyValue(key, FLOAT32, value)


def bool_value(key: str, value: bool) -> GGUFKeyValue:
    return GGUFKeyValue(key, BOOL, value)


def string(key: str, value: str) -> GGUFKeyValue:
    return GGUFKeyValue(key, STRING, value)


def string_array(key: str, values: Sequence[str]) -> GGUFKeyValue:
    return GGUFKeyValue(key, ARRAY, GGUFArray(STRING, tuple(values)))


def int32_array(key: str, values: Sequence[int]) -> GGUFKeyValue:
    return GGUFKeyValue(key, ARRAY, GGUFArray(INT32, tuple(values)))


def float32_array(key: str, values: Sequence[float]) -> GGUFKeyValue:
    return GGUFKeyValue(key, ARRAY, GGUFArray(FLOAT32, tuple(values)))
