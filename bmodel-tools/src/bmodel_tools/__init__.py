"""Host-side planning and artifact utilities for Sophgo TPU bmodels.

The package deliberately keeps ``tpu_mlir`` out of its import graph.  Only the
conversion path (``bmodel_tools.convert``) imports the compiler, lazily, after
checking the Python interpreter version.
"""

__version__ = "0.1.0"
TOOL_NAME = "bmodel-tools"
