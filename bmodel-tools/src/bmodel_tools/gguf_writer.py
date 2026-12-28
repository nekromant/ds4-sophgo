"""Minimal GGUF v2/v3 reader and writer used by the M0 scaffold.

The implementation is intentionally small and standard-library-only.  It reads
metadata and the tensor directory without touching tensor payloads and writes
the compact tokenizer/metadata artifact with either no tensor directory or
zero-element entries.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

from .errors import GGUFFormatError, TokenizerSynthesisError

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


def copy_qwen4_tokenizer_gguf(
    source: Path | str, destination: Path | str
) -> GGUFDocument:
    """Copy a ``qwen4exp`` GGUF's metadata/tokenizer with ``n_tensors=0``.

    The source is the public metadata/tokenizer/table GGUF; only its header and
    metadata records are read.  The 41 GB table payload is never copied or
    hashed.
    """

    document = read_gguf(source, read_tensors=False)
    architecture = document.metadata.get("general.architecture")
    if str(architecture) != "qwen4exp":
        raise TokenizerSynthesisError(
            f"tokenizer GGUF {source} has general.architecture={architecture!r}; "
            "expected 'qwen4exp'"
        )
    tokens = document.metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise TokenizerSynthesisError(
            f"tokenizer GGUF {source} has no tokenizer.ggml.tokens array"
        )
    if len(tokens) > 248320:
        raise TokenizerSynthesisError(
            f"tokenizer GGUF {source} has {len(tokens)} tokens; Qwen4 reserves at "
            "most 248320 ids"
        )
    return write_gguf(destination, document.kv, tensors=())


TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4
TOKEN_TYPE_UNUSED = 5
TOKEN_TYPE_BYTE = 6

TOKENIZER_CONFIG_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
    "quantize_config.json",
    "quantization_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "added_tokens.json",
)


@dataclass(frozen=True)
class TokenizerSynthesisResult:
    path: Path
    vocab_size: int
    merges: int
    token_types: tuple[int, ...]
    special_ids: dict[str, int | None]
    chat_template_present: bool
    warnings: tuple[str, ...] = ()
    tokenizer_source: str = "hf_compat"
    architecture: str = "qwen2"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "vocab_size": self.vocab_size,
            "merges": self.merges,
            "token_types": list(self.token_types),
            "special_ids": dict(self.special_ids),
            "chat_template_present": self.chat_template_present,
            "warnings": list(self.warnings),
            "tokenizer_source": self.tokenizer_source,
            "architecture": self.architecture,
        }


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TokenizerSynthesisError(f"cannot parse {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TokenizerSynthesisError(f"{path} must contain a JSON object")
    return value


def _token_id_from_value(value: Any, vocab: Mapping[str, int]) -> int | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value in vocab:
            return vocab[value]
        return None
    if isinstance(value, dict):
        for key in ("id", "content", "token"):
            if key in value:
                resolved = _token_id_from_value(value[key], vocab)
                if resolved is not None:
                    return resolved
    return None


def _normalize_merges(raw: Any) -> list[str]:
    if not raw:
        return []
    merges: list[str] = []
    for item in raw:
        if isinstance(item, str):
            merges.append(item)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            merges.append(f"{item[0]} {item[1]}")
        else:
            raise TokenizerSynthesisError(f"unsupported tokenizer merge entry {item!r}")
    return merges


def _choose_chat_template(raw: Any) -> str | None:
    if isinstance(raw, str) and raw.strip():
        return raw
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict) and isinstance(entry.get("template"), str):
                if entry.get("name") in (None, "default", "tool_use"):
                    return entry["template"]
        for entry in raw:
            if isinstance(entry, dict) and isinstance(entry.get("template"), str):
                return entry["template"]
    if isinstance(raw, dict) and isinstance(raw.get("default"), str):
        return raw["default"]
    return None


def _fallback_hf_tokenizer(source_directory: Path) -> dict[str, Any]:
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise TokenizerSynthesisError(
            "tokenizer.json is missing and transformers.AutoTokenizer is not "
            "installed for the fallback path"
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(
        str(source_directory),
        local_files_only=True,
        trust_remote_code=False,
    )
    vocab = dict(tokenizer.get_vocab())
    backend = getattr(tokenizer, "backend_tokenizer", None)
    merges: list[str] = []
    if backend is not None:
        model = getattr(backend, "model", None)
        merges = _normalize_merges(getattr(model, "merges", []) or [])
    added: dict[int, Any] = {}
    decoder = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    for token_id, token in decoder.items():
        added[int(token_id)] = {
            "content": getattr(token, "content", str(token)),
            "special": bool(getattr(token, "special", False)),
        }
    return {
        "vocab": vocab,
        "merges": merges,
        "added": added,
        "chat_template": getattr(tokenizer, "chat_template", None),
    }


def _standalone_chat_template(source_directory: Path) -> str | None:
    """Read ``chat_template.jinja`` or ``chat_template.json`` when present."""

    jinja = source_directory / "chat_template.jinja"
    if jinja.is_file():
        try:
            text = jinja.read_text(encoding="utf-8")
        except OSError:
            text = ""
        if text.strip():
            return text
    document = _read_json(source_directory / "chat_template.json")
    if isinstance(document, dict):
        for key in ("chat_template", "default", "template"):
            value = document.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None


def _gather_hf_tokenizer(
    source_directory: Path, *, qwen4: bool = False
) -> dict[str, Any]:
    tokenizer_json_path = source_directory / "tokenizer.json"
    compat_path = source_directory / "tokenizer-compat" / "tokenizer.json"
    if qwen4 and compat_path.is_file():
        tokenizer_json_path = compat_path
    tokenizer_json = _read_json(tokenizer_json_path)
    tokenizer_config = _read_json(source_directory / "tokenizer_config.json") or {}
    special_map = _read_json(source_directory / "special_tokens_map.json") or {}

    if tokenizer_json is None:
        if qwen4:
            raise TokenizerSynthesisError(
                "the Qwen4 HF source has no tokenizer-compat/tokenizer.json or "
                "tokenizer.json; pass --tokenizer-gguf PATH (or set "
                "BMODEL_TOOLS_QWEN4_TOKENIZER_GGUF) with the public qwen4exp GGUF "
                "instead of inventing token ids"
            )
        fallback = _fallback_hf_tokenizer(source_directory)
        fallback["chat_template"] = (
            fallback.get("chat_template")
            or tokenizer_config.get("chat_template")
            or _standalone_chat_template(source_directory)
        )
        fallback["special_map"] = special_map
        return fallback

    model = tokenizer_json.get("model")
    if not isinstance(model, dict):
        raise TokenizerSynthesisError("tokenizer.json has no model object")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict):
        raise TokenizerSynthesisError("tokenizer.json model.vocab must be an object")
    merges = _normalize_merges(model.get("merges"))

    added: dict[int, Any] = {}
    for entry in tokenizer_json.get("added_tokens", []) or []:
        if not isinstance(entry, dict) or "id" not in entry:
            continue
        added[int(entry["id"])] = {
            "content": str(entry.get("content", "")),
            "special": bool(entry.get("special", False)),
        }
    decoder = tokenizer_config.get("added_tokens_decoder")
    if isinstance(decoder, dict):
        for raw_id, entry in decoder.items():
            if not isinstance(entry, dict):
                continue
            added[int(raw_id)] = {
                "content": str(entry.get("content", "")),
                "special": bool(entry.get("special", False)),
            }

    return {
        "vocab": vocab,
        "merges": merges,
        "added": added,
        "chat_template": (
            tokenizer_config.get("chat_template")
            or _standalone_chat_template(source_directory)
        ),
        "special_map": special_map,
        "tokenizer_config": tokenizer_config,
    }


def synthesize_hf_tokenizer_gguf(
    source_directory: Path | str,
    destination: Path | str,
    *,
    model_info: Any = None,
    context_length: int | None = None,
    tensor_mode: str = "omit",
) -> TokenizerSynthesisResult:
    """Write a compact metadata-only GGUF from HF tokenizer files.

    The writer never copies tensor payloads.  ``tensor_mode='omit'`` writes
    ``n_tensors = 0``; ``'zero'`` is kept for compatibility tests but also has no
    tensors because a tokenizer-only document has none to begin with.
    """

    if model_info is None:
        raise TokenizerSynthesisError("model_info is required for HF tokenizer synthesis")
    if tensor_mode not in {"omit", "zero"}:
        raise TokenizerSynthesisError(
            f"unsupported tensor mode {tensor_mode!r}; expected 'omit' or 'zero'"
        )
    source_directory = Path(source_directory)
    destination = Path(destination)
    vocab_size = int(model_info.vocab_size)
    if vocab_size <= 0:
        raise TokenizerSynthesisError(f"model vocab_size must be positive, got {vocab_size}")

    qwen4 = str(getattr(model_info, "model_type", "")).lower() in (
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4exp",
    ) or bool(getattr(model_info, "is_qwen4", False))
    if qwen4 and vocab_size > 248320:
        raise TokenizerSynthesisError(
            f"Qwen4 vocab_size {vocab_size} exceeds the reserved 248320 ids"
        )
    gathered = _gather_hf_tokenizer(source_directory, qwen4=qwen4)
    vocab: dict[str, int] = {str(key): int(value) for key, value in gathered["vocab"].items()}
    merges: list[str] = list(gathered["merges"])
    added: dict[int, Any] = dict(gathered.get("added", {}))
    special_map = dict(gathered.get("special_map") or {})

    tokens: list[str] = [f"<|unused_{token_id}|>" for token_id in range(vocab_size)]
    token_types: list[int] = [TOKEN_TYPE_UNUSED] * vocab_size

    # Base vocabulary first, then added/special tokens overwrite their ids.
    for token, raw_id in vocab.items():
        token_id = int(raw_id)
        if token_id < 0 or token_id >= vocab_size:
            raise TokenizerSynthesisError(
                f"tokenizer.json maps token {token!r} to id {token_id}, which is "
                f">= vocab_size {vocab_size}"
            )
        tokens[token_id] = token
        token_types[token_id] = TOKEN_TYPE_NORMAL

    for token_id, entry in added.items():
        if token_id < 0 or token_id >= vocab_size:
            raise TokenizerSynthesisError(
                "tokenizer_config.json maps an added token to id "
                f"{token_id}, which is >= vocab_size {vocab_size}"
            )
        tokens[token_id] = str(entry.get("content", "")) or tokens[token_id]
        token_types[token_id] = (
            TOKEN_TYPE_CONTROL if entry.get("special") else TOKEN_TYPE_USER_DEFINED
        )

    # Special-token strings may live in the base vocab or in added_tokens.
    token_to_id = dict(vocab)
    for token_id, entry in added.items():
        token_to_id[str(entry.get("content", ""))] = token_id
    special_ids: dict[str, int | None] = {}
    for name in ("bos", "eos", "unk", "pad"):
        special_ids[name] = _token_id_from_value(
            special_map.get(f"{name}_token"), token_to_id
        )
    # tokenizer_config may name special tokens instead of the map.
    tokenizer_config = gathered.get("tokenizer_config") or {}
    for name in ("bos", "eos", "unk", "pad"):
        if special_ids.get(name) is None:
            special_ids[name] = _token_id_from_value(
                tokenizer_config.get(f"{name}_token"), token_to_id
            )
    for name in ("unk", "pad"):
        token_id = special_ids.get(name)
        if token_id is not None and 0 <= token_id < vocab_size:
            token_types[token_id] = TOKEN_TYPE_UNKNOWN if name == "unk" else TOKEN_TYPE_CONTROL
    if special_ids.get("bos") is None:
        # Qwen2 has no explicit BOS; <|endoftext|> (pad_token) is the
        # conventional beginning token, with eos as the last resort.
        special_ids["bos"] = special_ids.get("pad") or special_ids.get("eos")

    chat_template_raw = gathered.get("chat_template")
    chat_template = _choose_chat_template(chat_template_raw)
    warning_messages: list[str] = []
    if chat_template is None:
        warning_messages.append(
            "tokenizer configuration has no chat template; tokenizer.chat_template "
            "was omitted rather than invented"
        )
        warnings.warn(warning_messages[-1], UserWarning, stacklevel=2)

    resolved_context = int(context_length or model_info.max_position_embeddings)
    name = str(getattr(model_info, "name", None) or source_directory.name)
    model_type = str(getattr(model_info, "model_type", "qwen2")).lower()
    if model_type in ("qwen4_moe", "qwen4_moe_text", "qwen4exp") or bool(
        getattr(model_info, "is_qwen4", False)
    ):
        architecture = "qwen4exp"
    elif model_type == "qwen3_5_moe" or model_type == "qwen35moe":
        architecture = "qwen35moe"
    elif model_type == "qwen3_5" or model_type == "qwen35":
        architecture = "qwen35"
    else:
        architecture = "qwen2"
    prefix = architecture + "."
    records: list[GGUFKeyValue] = [
        string("general.architecture", architecture),
        string("general.name", name),
        uint32(prefix + "block_count", int(model_info.n_layers)),
        uint32(prefix + "embedding_length", int(model_info.hidden_size)),
        uint32(prefix + "attention.head_count", int(model_info.n_heads)),
        uint32(prefix + "attention.head_count_kv", int(model_info.n_kv_heads)),
        uint32(prefix + "attention.key_length", int(model_info.head_dim)),
        uint32(prefix + "feed_forward_length", int(model_info.intermediate_size)),
        uint32(prefix + "context_length", resolved_context),
        uint32(prefix + "vocab_size", vocab_size),
        float32(prefix + "rope.freq_base", float(model_info.rope_theta)),
        float32(prefix + "rms_norm_eps", float(getattr(model_info, "rms_norm_eps", 1e-6))),
        string("tokenizer.ggml.model", "gpt2"),
        string("tokenizer.ggml.pre", "qwen4" if architecture == "qwen4exp" else "qwen2"),
        string_array("tokenizer.ggml.tokens", tokens),
        int32_array("tokenizer.ggml.token_type", token_types),
        string_array("tokenizer.ggml.merges", merges),
        int32("tokenizer.ggml.bos_token_id", int(special_ids.get("bos") or 0)),
        int32("tokenizer.ggml.eos_token_id", int(special_ids.get("eos") or 0)),
        int32("tokenizer.ggml.unknown_token_id", int(special_ids.get("unk") or 0)),
        int32("tokenizer.ggml.padding_token_id", int(special_ids.get("pad") or 0)),
        bool_value("tokenizer.ggml.add_bos_token", False),
        bool_value("tokenizer.ggml.add_space_prefix", False),
    ]
    if architecture == "qwen4exp":
        records.append(uint32(prefix + "attention.value_length", int(model_info.head_dim)))
        records.append(
            float32(
                prefix + "attention.layer_norm_rms_epsilon",
                float(getattr(model_info, "rms_norm_eps", 1e-6)),
            )
        )
        num_experts = int(getattr(model_info, "num_experts", 1) or 1)
        if num_experts > 1:
            records.extend(
                [
                    uint32(prefix + "expert_count", num_experts),
                    uint32(
                        prefix + "expert_used_count",
                        int(getattr(model_info, "num_experts_per_tok", 1) or 1),
                    ),
                    uint32(
                        prefix + "expert_feed_forward_length",
                        int(getattr(model_info, "moe_intermediate_size", 0) or 0),
                    ),
                    uint32(
                        prefix + "expert_shared_feed_forward_length",
                        int(
                            getattr(model_info, "shared_expert_intermediate_size", 0) or 0
                        ),
                    ),
                ]
            )
        layer_types = tuple(getattr(model_info, "layer_types", ()) or ())
        if layer_types:
            records.append(
                int32_array(
                    prefix + "attention.recurrent_layers",
                    [1 if value == "linear_attention" else 0 for value in layer_types],
                )
            )
            records.append(
                int32_array(
                    prefix + "attention.compress_ratios",
                    [4 for _ in layer_types],
                )
            )
        hc = getattr(model_info, "hyper_connection", None) or {}
        records.extend(
            [
                uint32(prefix + "hyper_connection.count", int(hc.get("count", 4) or 4)),
                uint32(
                    prefix + "hyper_connection.low_rank",
                    int(hc.get("low_rank", 256) or 256),
                ),
                uint32(prefix + "hyper_connection.dim", int(hc.get("dim", 0) or 0)),
                string(
                    prefix + "hyper_connection.mixer",
                    str(hc.get("mixer", "grouped_rms_lowrank_sigmoid")),
                ),
            ]
        )
        ple = getattr(model_info, "ple", None) or {}
        table = ple.get("table") or {}
        ple_heads = int(ple.get("num_heads", 16) or 16)
        records.extend(
            [
                int32_array(
                    prefix + "ple.layer_ids",
                    [int(value) for value in (ple.get("hf_layer_ids") or [2])],
                ),
                uint32(prefix + "ple.trunk_index", int(ple.get("trunk_index", 1) or 0)),
                uint32(prefix + "ple.ngram_size", int(ple.get("ngram_size", 3) or 3)),
                uint32(
                    prefix + "ple.heads_per_ngram",
                    int(ple.get("heads_per_ngram", 8) or 8),
                ),
                uint32(prefix + "ple.num_heads", ple_heads),
                uint32(prefix + "ple.head_dim", int(ple.get("head_dim", 128) or 128)),
                uint32(prefix + "ple.conv_kernel", int(ple.get("conv_kernel", 4) or 4)),
                int32(
                    prefix + "ple.eos_token_id",
                    int(ple.get("eos_token_id", 248044) or 248044),
                ),
                int32_array(
                    prefix + "ple.head_offsets",
                    [int(value) for value in (ple.get("head_offsets") or [])],
                ),
                int32_array(
                    prefix + "ple.head_vocab_sizes",
                    [int(value) for value in (ple.get("head_vocab_sizes") or [])],
                ),
                int32_array(
                    prefix + "ple.layer_multipliers",
                    [int(value) for value in (ple.get("layer_multipliers") or [])],
                ),
                uint64(prefix + "ple.table_rows", int(table.get("rows", 0) or 0)),
                uint32(
                    prefix + "ple.table_head_dim",
                    int(table.get("head_dim", 128) or 128),
                ),
                uint64(prefix + "ple.table_bytes", int(table.get("bytes", 0) or 0)),
                uint32(
                    prefix + "ple.shard_count", int(table.get("shard_count", 0) or 0)
                ),
                string(
                    prefix + "ple.tensor_pattern",
                    str(table.get("tensor_pattern", "")),
                ),
                bool_value(
                    prefix + "ple.table_present",
                    bool(table.get("present", False)),
                ),
            ]
        )
        qsa = getattr(model_info, "qsa", None) or {}
        records.extend(
            [
                uint32(
                    prefix + "attention.indexer.head_count",
                    int(qsa.get("query_heads", 4) or 4),
                ),
                uint32(
                    prefix + "attention.indexer.head_count_kv",
                    int(qsa.get("kv_heads", 1) or 1),
                ),
                uint32(
                    prefix + "attention.indexer.key_length",
                    int(qsa.get("head_dim", 128) or 128),
                ),
                uint32(
                    prefix + "attention.indexer.budget",
                    int(qsa.get("budget", 2048) or 2048),
                ),
                uint32(
                    prefix + "attention.indexer.compress_ratio",
                    int(qsa.get("compress_ratio", 4) or 4),
                ),
                string(prefix + "attention.indexer.mode", str(qsa.get("mode", "dense_fallback"))),
                bool_value(prefix + "attention.indexer.exact", bool(qsa.get("exact", False))),
            ]
        )
        linear = getattr(model_info, "linear_attention", None) or {}
        if linear:
            records.extend(
                [
                    uint32(
                        prefix + "ssm.group_count",
                        int(linear.get("num_key_heads", 0) or 0),
                    ),
                    uint32(
                        prefix + "ssm.time_step_rank",
                        int(linear.get("num_value_heads", 0) or 0),
                    ),
                    uint32(
                        prefix + "ssm.state_size",
                        int(linear.get("key_head_dim", 0) or 0),
                    ),
                    uint32(
                        prefix + "ssm.conv_kernel",
                        int(linear.get("conv_kernel_dim", 0) or 0),
                    ),
                ]
            )
        mtp_layers = int(getattr(model_info, "mtp_num_hidden_layers", 0) or 0)
        if mtp_layers > 0:
            records.append(uint32(prefix + "nextn_predict_layers", mtp_layers))
        mrope = tuple(getattr(model_info, "mrope_section", ()) or ())
        rope_dimension = int(
            round(
                int(model_info.head_dim)
                * float(getattr(model_info, "partial_rotary_factor", 1.0))
            )
        )
        records.append(uint32(prefix + "rope.dimension_count", rope_dimension))
        if mrope:
            records.append(int32_array(prefix + "rope.dimension_sections", list(mrope) + [0]))
        records.append(
            float32(
                prefix + "partial_rotary_factor",
                float(getattr(model_info, "partial_rotary_factor", 1.0)),
            )
        )
    elif architecture in ("qwen35moe", "qwen35"):
        num_experts = int(getattr(model_info, "num_experts", 1) or 1)
        if num_experts > 1:
            records.extend(
                [
                    uint32(prefix + "expert_count", num_experts),
                    uint32(
                        prefix + "expert_used_count",
                        int(getattr(model_info, "num_experts_per_tok", 1) or 1),
                    ),
                    uint32(
                        prefix + "expert_feed_forward_length",
                        int(getattr(model_info, "moe_intermediate_size", 0) or 0),
                    ),
                    uint32(
                        prefix + "expert_shared_feed_forward_length",
                        int(
                            getattr(model_info, "shared_expert_intermediate_size", 0) or 0
                        ),
                    ),
                ]
            )
        linear = getattr(model_info, "linear_attention", None) or {}
        if linear:
            records.extend(
                [
                    uint32(
                        prefix + "ssm.group_count",
                        int(linear.get("num_key_heads", 0) or 0),
                    ),
                    uint32(
                        prefix + "ssm.time_step_rank",
                        int(linear.get("num_value_heads", 0) or 0),
                    ),
                    uint32(
                        prefix + "ssm.state_size",
                        int(linear.get("key_head_dim", 0) or 0),
                    ),
                    uint32(
                        prefix + "ssm.conv_kernel",
                        int(linear.get("conv_kernel_dim", 0) or 0),
                    ),
                ]
            )
        layer_types = tuple(getattr(model_info, "layer_types", ()) or ())
        if layer_types:
            full_indexes = [
                index
                for index, value in enumerate(layer_types)
                if value == "full_attention"
            ]
            interval = 0
            for candidate in range(1, len(layer_types) + 1):
                if [
                    index
                    for index in range(len(layer_types))
                    if index % candidate == candidate - 1
                ] == full_indexes:
                    interval = candidate
                    break
            if interval > 0:
                records.append(uint32(prefix + "full_attention_interval", interval))
            else:
                records.append(string_array(prefix + "layer_types", layer_types))
        mtp_layers = int(getattr(model_info, "mtp_num_hidden_layers", 0) or 0)
        if mtp_layers > 0:
            records.append(uint32(prefix + "nextn_predict_layers", mtp_layers))
    if chat_template is not None:
        records.append(string("tokenizer.chat_template", chat_template))

    # A tokenizer-only document has no tensors in either mode.  Never emit a
    # real-shape entry without a payload.
    write_gguf(destination, records, tensors=())
    return TokenizerSynthesisResult(
        path=destination,
        vocab_size=vocab_size,
        merges=len(merges),
        token_types=tuple(token_types),
        special_ids=special_ids,
        chat_template_present=chat_template is not None,
        warnings=tuple(warning_messages),
        tokenizer_source="hf_compat",
        architecture=architecture,
    )


def copy_hf_config(source_directory: Path | str, config_directory: Path | str) -> list[Path]:
    """Copy metadata/tokenizer files into the output ``config/`` directory."""

    source_directory = Path(source_directory)
    config_directory = Path(config_directory)
    config_directory.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    names: set[str] = set(TOKENIZER_CONFIG_FILES)
    try:
        names.update(path.name for path in source_directory.glob("tokenizer*") if path.is_file())
    except OSError as exc:
        raise TokenizerSynthesisError(f"cannot scan {source_directory}: {exc}") from exc
    for name in sorted(names):
        source = source_directory / name
        if not source.is_file():
            continue
        destination = config_directory / name
        try:
            shutil.copy2(source, destination)
        except OSError as exc:
            raise TokenizerSynthesisError(f"cannot copy {source} to {destination}: {exc}") from exc
        copied.append(destination)
    return copied


# Small constructors keep fixtures and callers explicit about GGUF value types.
def uint32(key: str, value: int) -> GGUFKeyValue:
    return GGUFKeyValue(key, UINT32, value)


def int32(key: str, value: int) -> GGUFKeyValue:
    return GGUFKeyValue(key, INT32, value)


def uint64(key: str, value: int) -> GGUFKeyValue:
    return GGUFKeyValue(key, UINT64, value)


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
