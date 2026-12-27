"""Typed user-facing errors and stable CLI exit codes."""

from __future__ import annotations

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_CONVERSION_PENDING = 3
EXIT_SOURCE = 4
EXIT_POLICY = 5
EXIT_MANIFEST = 6
EXIT_IO = 7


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


class CompilerEnvironmentError(BmodelToolsError):
    """Conversion was requested outside the Python 3.10 / tpu_mlir environment.

    This shares the documented conversion-pending exit code because no
    conversion happened and no artifact was written; the message distinguishes
    the missing environment from the M1 integration boundary.
    """

    exit_code = EXIT_CONVERSION_PENDING


class CompilerIntegrationPending(BmodelToolsError):
    """M0 boundary: the plan resolved, but compilation lands in M1."""

    exit_code = EXIT_CONVERSION_PENDING


class NotImplementedInM0(BmodelToolsError):
    """A deliberately deferred feature that returns in M1."""

    exit_code = EXIT_CONVERSION_PENDING
