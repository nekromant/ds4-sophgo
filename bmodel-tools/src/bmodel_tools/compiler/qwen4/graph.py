"""Semantic Qwen4 graph recorder used by the host-only unit tests.

The recorder is deliberately compiler-free.  It captures the HC/PLE/QSA op
sequence and tensor signatures so the graph builder can be tested on a host
without ``tpu_mlir``, a device, or any weights.  A real ``tpu_mlir`` lowering is
selected separately by the compiler adapter; this module never claims that a
recorded graph is a compiled bmodel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RecordedOp:
    kind: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "attrs": dict(self.attrs),
        }


@dataclass
class RecordedGraph:
    """One net's semantic op list plus input/output/weight signatures."""

    net: str
    inputs: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    weights: dict[str, list[int]] = field(default_factory=dict)
    ops: list[RecordedOp] = field(default_factory=list)

    def input(self, name: str, shape: tuple[int, ...], dtype: str) -> str:
        self.inputs.append({"name": name, "shape": list(shape), "dtype": dtype})
        return name

    def output(self, name: str, shape: tuple[int, ...], dtype: str) -> str:
        self.outputs.append({"name": name, "shape": list(shape), "dtype": dtype})
        return name

    def weight(self, name: str, shape: tuple[int, ...]) -> str:
        self.weights[name] = list(shape)
        return name

    def op(self, kind: str, *inputs: str, outputs: tuple[str, ...] = (), **attrs: Any) -> str:
        out = outputs or (f"{kind}_{len(self.ops)}",)
        self.ops.append(
            RecordedOp(
                kind=str(kind),
                inputs=tuple(str(value) for value in inputs),
                outputs=tuple(str(value) for value in out),
                attrs=dict(attrs),
            )
        )
        return out[0]

    @property
    def op_kinds(self) -> tuple[str, ...]:
        return tuple(op.kind for op in self.ops)

    def to_dict(self) -> dict[str, Any]:
        return {
            "net": self.net,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "weights": dict(self.weights),
            "ops": [op.to_dict() for op in self.ops],
        }

    def save(self, path: Path) -> Path:
        """Write a human-readable trace (never a compilable MLIR module)."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"// bmodel-tools Qwen4 semantic graph trace: {self.net}",
            "// This is a unit-test recording, not a compilable MLIR module.",
            f"// inputs: {self.inputs}",
            f"// outputs: {self.outputs}",
            f"// weights: {sorted(self.weights)}",
        ]
        for op in self.ops:
            lines.append(f"// {op.kind} {list(op.inputs)} -> {list(op.outputs)} {op.attrs}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


__all__ = ["RecordedGraph", "RecordedOp"]
