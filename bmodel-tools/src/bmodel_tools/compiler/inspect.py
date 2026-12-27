"""Parse ``model_tool --print``/``--info`` output into net signatures.

``model_tool --print`` emits flatbuffer JSON; ``--info`` emits the human-readable
inventory used by the reference comparison (net name, dynamic marker, address
mode, tensor name/shape/dtype, and memory totals).  Both parsers are pure and
network/device-free so they can be unit-tested with captured text.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import CompileError

# bmodel::DataType enum ordering from tpu-mlir's bm_tool.hpp.
BMODEL_DTYPE_NAMES: tuple[str, ...] = (
    "float32",
    "float16",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "bfloat16",
    "int4",
    "uint4",
)

_DTYPE_ALIASES = {
    "f32": "float32",
    "fp32": "float32",
    "float32": "float32",
    "f16": "float16",
    "fp16": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "i8": "int8",
    "int8": "int8",
    "u8": "uint8",
    "uint8": "uint8",
    "i16": "int16",
    "int16": "int16",
    "u16": "uint16",
    "uint16": "uint16",
    "i32": "int32",
    "int32": "int32",
    "u32": "uint32",
    "uint32": "uint32",
    "int4": "int4",
    "uint4": "uint4",
}

_NET_LINE = re.compile(r"^net\s+(\d+):\s+\[(?P<name>[^\]]+)\]\s+(?P<kind>\w+)")
_TENSOR_LINE = re.compile(
    r"^(?P<direction>input|output):\s+(?:devid\(\d+\)\s+)?"
    r"(?P<name>[^,]+),\s+\[(?P<shape>[^\]]*)\],\s+(?P<dtype>[\w]+)"
)
_MEMORY_LINE = re.compile(r"^device mem size:\s+(?P<total>\d+)")
_ADDR_LINE = re.compile(r"^addr mode:\s+(?P<mode>\w+)")


def normalize_addr_mode(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return {"0": "basic", "1": "io_alone", "basic": "basic", "io_alone": "io_alone"}.get(
        text, text
    )


def normalize_dtype(value: Any) -> str:
    if isinstance(value, int) and 0 <= value < len(BMODEL_DTYPE_NAMES):
        return BMODEL_DTYPE_NAMES[value]
    text = str(value).strip().lower()
    return _DTYPE_ALIASES.get(text, text)


@dataclass(frozen=True)
class TensorSignature:
    name: str
    shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype}


@dataclass(frozen=True)
class NetSignature:
    name: str
    inputs: tuple[TensorSignature, ...] = field(default_factory=tuple)
    outputs: tuple[TensorSignature, ...] = field(default_factory=tuple)
    dynamic: bool = False
    addr_mode: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "inputs": [tensor.to_dict() for tensor in self.inputs],
            "outputs": [tensor.to_dict() for tensor in self.outputs],
            "dynamic": self.dynamic,
            "addr_mode": self.addr_mode,
        }

    def input(self, name: str) -> TensorSignature | None:
        return next((tensor for tensor in self.inputs if tensor.name == name), None)

    def output(self, name: str) -> TensorSignature | None:
        return next((tensor for tensor in self.outputs if tensor.name == name), None)


@dataclass(frozen=True)
class BmodelInspection:
    path: Path
    nets: tuple[NetSignature, ...]
    device_mem_bytes: int | None = None
    weight_mem_bytes: int | None = None
    host_mem_bytes: int | None = None
    format: str = "info"
    raw_text: str = ""

    @property
    def by_name(self) -> dict[str, NetSignature]:
        return {net.name: net for net in self.nets}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(net.name for net in self.nets)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "format": self.format,
            "nets": [net.to_dict() for net in self.nets],
            "memory": {
                "device_bytes": self.device_mem_bytes,
                "weight_bytes": self.weight_mem_bytes,
                "host_bytes": self.host_mem_bytes,
            },
        }


def _parse_shape(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        token = token.removeprefix("max:")
        try:
            parts.append(int(token))
        except ValueError:
            # Dynamic/unknown markers are not representable in the static
            # comparison; keep a zero so callers can flag it explicitly.
            parts.append(0)
    return tuple(parts)


def parse_model_tool_info(text: str, *, path: Path | str = "<memory>") -> BmodelInspection:
    """Parse ``model_tool --info`` human-readable output."""

    nets: list[NetSignature] = []
    current_name: str | None = None
    current_dynamic = False
    current_addr: str | None = None
    inputs: list[TensorSignature] = []
    outputs: list[TensorSignature] = []
    device_mem: int | None = None
    weight_mem: int | None = None

    def flush() -> None:
        nonlocal current_name, inputs, outputs, current_dynamic, current_addr
        if current_name is not None:
            nets.append(
                NetSignature(
                    name=current_name,
                    inputs=tuple(inputs),
                    outputs=tuple(outputs),
                    dynamic=current_dynamic,
                    addr_mode=current_addr,
                )
            )
        current_name = None
        inputs = []
        outputs = []
        current_dynamic = False
        current_addr = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        net_match = _NET_LINE.match(line)
        if net_match:
            flush()
            current_name = net_match.group("name")
            current_dynamic = net_match.group("kind") == "dynamic"
            continue
        addr_match = _ADDR_LINE.match(line)
        if addr_match:
            current_addr = normalize_addr_mode(addr_match.group("mode"))
            continue
        tensor_match = _TENSOR_LINE.match(line)
        if tensor_match and current_name is not None:
            tensor = TensorSignature(
                name=tensor_match.group("name").strip(),
                shape=_parse_shape(tensor_match.group("shape")),
                dtype=normalize_dtype(tensor_match.group("dtype")),
            )
            if tensor_match.group("direction") == "input":
                if not any(existing.name == tensor.name for existing in inputs):
                    inputs.append(tensor)
            else:
                if not any(existing.name == tensor.name for existing in outputs):
                    outputs.append(tensor)
            continue
        mem_match = _MEMORY_LINE.match(line)
        if mem_match:
            device_mem = int(mem_match.group("total"))
            weight_match = re.search(r"weight:\s*(\d+)", line)
            if weight_match:
                weight_mem = int(weight_match.group(1))

    flush()
    if not nets:
        raise CompileError(
            "model_tool --info produced no recognizable net inventory; "
            f"first 400 characters: {text[:400]!r}"
        )
    return BmodelInspection(
        path=Path(path),
        nets=tuple(nets),
        device_mem_bytes=device_mem,
        weight_mem_bytes=weight_mem,
        format="info",
        raw_text=text,
    )


def _json_shape(value: Any) -> tuple[int, ...]:
    if isinstance(value, list):
        if value and all(isinstance(item, (int, float)) for item in value):
            return tuple(int(item) for item in value)
        if len(value) == 1:
            return _json_shape(value[0])
        parts: list[int] = []
        for item in value:
            parts.extend(_json_shape(item))
        return tuple(parts)
    if isinstance(value, dict):
        for key in ("dim", "dims", "shape"):
            if key in value:
                return _json_shape(value[key])
        return tuple()
    return tuple()


def _json_tensor(value: Any) -> TensorSignature | None:
    if not isinstance(value, dict) or "name" not in value:
        return None
    name = str(value["name"])
    shape_value = value.get("shape", value.get("dims", ()))
    if isinstance(shape_value, dict):
        shape = _json_shape(shape_value)
    else:
        shape = _json_shape(shape_value)
    dtype = value.get("dtype", value.get("data_type", "unknown"))
    return TensorSignature(name=name, shape=shape, dtype=normalize_dtype(dtype))


def parse_model_tool_print(text: str, *, path: Path | str = "<memory>") -> BmodelInspection:
    """Parse ``model_tool --print`` flatbuffer JSON output.

    The flatbuffer JSON schema is nested; instead of hard-coding it, walk the
    tree and collect dictionaries that look like a net (``name`` plus
    ``input_tensor``/``output_tensor``).  A malformed/non-JSON document falls
    back to ``--info`` parsing, which is also useful for captured test data.
    """

    try:
        document = json.loads(text)
    except json.JSONDecodeError as first_error:
        # The flatbuffers text dump uses unquoted object keys, e.g.
        # ``net: [ { name: "embedding", ... } ]``.  Quote the keys (leaving
        # quoted string values alone) so a standard JSON parser can read it.
        quoted = re.sub(
            r'([{,\[]\s*)([A-Za-z_][A-Za-z0-9_.]*)\s*:',
            r'\1"\2":',
            text,
        )
        try:
            document = json.loads(quoted)
        except json.JSONDecodeError as exc:
            try:
                return parse_model_tool_info(text, path=path)
            except CompileError:
                raise CompileError(
                    f"model_tool --print is not valid JSON: {first_error}; "
                    f"after key quoting: {exc}"
                ) from exc

    nets: list[NetSignature] = []
    seen: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "name" in node and (
                "parameter" in node
                or "input_tensor" in node
                or "output_tensor" in node
            ):
                name = str(node["name"])
                if name not in seen:
                    seen.add(name)
                    parameters = node.get("parameter", node)
                    if isinstance(parameters, list):
                        tensors = parameters
                    else:
                        tensors = [parameters]
                    inputs: list[TensorSignature] = []
                    outputs: list[TensorSignature] = []
                    for parameter in tensors:
                        if not isinstance(parameter, dict):
                            continue
                        for item in parameter.get("input_tensor", []) or []:
                            tensor = _json_tensor(item)
                            if tensor is not None:
                                inputs.append(tensor)
                        for item in parameter.get("output_tensor", []) or []:
                            tensor = _json_tensor(item)
                            if tensor is not None:
                                outputs.append(tensor)
                    dynamic = False
                    if isinstance(parameters, list) and parameters:
                        dynamic = bool(parameters[0].get("is_dynamic", False))
                    addr_mode = node.get("addr_mode")
                    nets.append(
                        NetSignature(
                            name=name,
                            inputs=tuple(inputs),
                            outputs=tuple(outputs),
                            dynamic=dynamic,
                            addr_mode=normalize_addr_mode(addr_mode),
                        )
                    )
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(document)
    if not nets:
        raise CompileError("model_tool --print JSON contains no net signatures")
    return BmodelInspection(
        path=Path(path),
        nets=tuple(nets),
        format="print",
        raw_text=text,
    )


def inspect_bmodel(
    model_tool: str,
    path: Path | str,
    *,
    run: Any | None = None,
    timeout: int = 120,
    log_path: Path | None = None,
) -> BmodelInspection:
    """Run ``model_tool --print`` then ``--info`` and merge the best result."""

    runner = run or subprocess.run
    info_text = ""
    print_text = ""
    try:
        completed = runner(
            [model_tool, "--info", str(path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        info_text = (getattr(completed, "stdout", "") or "") + (
            getattr(completed, "stderr", "") or ""
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CompileError(f"cannot run {model_tool} --info on {path}: {exc}") from exc
    try:
        completed = runner(
            [model_tool, "--print", str(path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        print_text = (getattr(completed, "stdout", "") or "") + (
            getattr(completed, "stderr", "") or ""
        )
    except (OSError, subprocess.SubprocessError):
        print_text = ""

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "=== model_tool --info ===\n"
            + info_text
            + "\n=== model_tool --print ===\n"
            + print_text,
            encoding="utf-8",
        )

    info_inspection: BmodelInspection | None = None
    try:
        info_inspection = parse_model_tool_info(info_text, path=path)
    except CompileError:
        info_inspection = None

    if print_text.strip():
        try:
            printed = parse_model_tool_print(print_text, path=path)
        except CompileError:
            printed = None
        if printed is not None and printed.nets:
            # ``--print`` does not carry memory totals; keep them from --info.
            if info_inspection is not None:
                return BmodelInspection(
                    path=printed.path,
                    nets=printed.nets,
                    device_mem_bytes=info_inspection.device_mem_bytes,
                    weight_mem_bytes=info_inspection.weight_mem_bytes,
                    host_mem_bytes=info_inspection.host_mem_bytes,
                    format="print",
                    raw_text=print_text,
                )
            return printed

    if info_inspection is not None:
        return BmodelInspection(
            path=info_inspection.path,
            nets=info_inspection.nets,
            device_mem_bytes=info_inspection.device_mem_bytes,
            weight_mem_bytes=info_inspection.weight_mem_bytes,
            host_mem_bytes=info_inspection.host_mem_bytes,
            format="info",
            raw_text=info_text,
        )
    raise CompileError(f"model_tool could not inspect {path}")


__all__ = [
    "BMODEL_DTYPE_NAMES",
    "BmodelInspection",
    "NetSignature",
    "TensorSignature",
    "inspect_bmodel",
    "normalize_dtype",
    "parse_model_tool_info",
    "parse_model_tool_print",
]
