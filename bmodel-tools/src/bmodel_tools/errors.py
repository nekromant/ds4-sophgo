"""Typed user-facing errors and stable CLI exit codes."""

from __future__ import annotations

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_COMPILER = 3
EXIT_CONVERSION_PENDING = 3
EXIT_SOURCE = 4
EXIT_POLICY = 5
EXIT_MANIFEST = 6
EXIT_COMPILE = 7
EXIT_IO = 7
EXIT_COMPARISON = 8


class BmodelToolsError(Exception):
    """Base class for errors that should be printed without a traceback."""

    exit_code = EXIT_INTERNAL

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UsageError(BmodelToolsError):
    """Invalid command line usage beyond argparse's own checks."""

    exit_code = EXIT_USAGE


class SourceResolutionError(BmodelToolsError):
    """The model source could not be resolved unambiguously."""

    exit_code = EXIT_SOURCE


class Qwen4GGUFWeightsNotImplemented(SourceResolutionError):
    """The M3 Qwen4 route supports the HF weight path only.

    The public ``qwen4exp`` GGUF is the metadata/tokenizer/table source.  Direct
    weight conversion from it is a separate loader/quant-mapping project.
    """

    exit_code = EXIT_SOURCE


class PolicyError(BmodelToolsError):
    """The requested or derived policy is contradictory or unsupported."""

    exit_code = EXIT_POLICY


class InfoError(BmodelToolsError):
    """Model metadata is missing a required dimension or is malformed."""

    exit_code = EXIT_POLICY


class ManifestError(BmodelToolsError):
    """The manifest is invalid or its artifacts are missing."""

    exit_code = EXIT_MANIFEST


class GGUFFormatError(BmodelToolsError):
    """A GGUF file is malformed or cannot be represented safely."""

    exit_code = EXIT_IO


class TokenizerSynthesisError(GGUFFormatError):
    """An HF tokenizer cannot be mapped onto the model vocabulary safely."""


class CompilerEnvironmentError(BmodelToolsError):
    """Conversion was requested outside the Python 3.10 / tpu_mlir environment.

    This shares the documented conversion-pending exit code because no
    conversion happened and no artifact was written; the message distinguishes
    the missing environment from the M1 integration boundary.
    """

    exit_code = EXIT_CONVERSION_PENDING


class CompilerAdapterError(BmodelToolsError):
    """The installed tpu_mlir wheel lacks a required converter surface."""

    exit_code = EXIT_COMPILER


class CompileError(BmodelToolsError):
    """A model_deploy.py or model_tool command failed or produced no artifact."""

    exit_code = EXIT_COMPILE


class CombineError(CompileError):
    """A bounded-memory or stock final-combine step failed."""

    exit_code = EXIT_COMPILE


class ComparisonError(BmodelToolsError):
    """Structural comparison failed or numeric proof was required but absent."""

    exit_code = EXIT_COMPARISON


class CompilerIntegrationPending(BmodelToolsError):
    """Historical M0 boundary retained for import compatibility; unused in M1."""

    exit_code = EXIT_CONVERSION_PENDING


class NotImplementedInM0(BmodelToolsError):
    """A deliberately deferred feature; unused once M1 landed."""

    exit_code = EXIT_CONVERSION_PENDING
