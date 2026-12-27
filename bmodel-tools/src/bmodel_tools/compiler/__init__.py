"""Python 3.10 compiler boundary for bmodel-tools.

Everything that imports ``tpu_mlir``/``llm`` or invokes a compiler binary lives
in this subpackage.  The rest of ``bmodel_tools`` (``cli``, ``info``,
``defaults``, ``memory``, ``source``, ``manifest``, ``gguf_writer``) stays
compiler-free so the host ``--info``/``--download`` path keeps working.
"""

from __future__ import annotations

from ..errors import (  # re-exported for convenient compiler-side imports
    CompilerAdapterError,
    CompilerEnvironmentError,
)
from .runtime import CompilerRuntime, probe

__all__ = [
    "CompilerAdapterError",
    "CompilerEnvironmentError",
    "CompilerRuntime",
    "probe",
]
