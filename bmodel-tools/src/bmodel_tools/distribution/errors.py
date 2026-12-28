"""Typed errors for the distribution workflow."""

from __future__ import annotations

from bmodel_tools.errors import EXIT_IO, EXIT_MANIFEST, EXIT_USAGE, BmodelToolsError

EXIT_DISTRIBUTION = 9


class DistributionError(BmodelToolsError):
    """Base class for publish/fetch failures."""

    exit_code = EXIT_DISTRIBUTION


class DistributionUsageError(DistributionError):
    """The publish/fetch invocation is ambiguous or missing a required value."""

    exit_code = EXIT_USAGE


class DistributionValidationError(DistributionError):
    """The artifact, manifest, comparison, or distribution contract is invalid."""

    exit_code = EXIT_MANIFEST


class DistributionStagingError(DistributionError):
    """The local staging tree could not be assembled safely."""

    exit_code = EXIT_IO


class DistributionUploadError(DistributionError):
    """An explicit upload was refused or failed."""

    exit_code = EXIT_DISTRIBUTION


class DistributionFetchError(DistributionError):
    """A fetched or local snapshot failed verification."""

    exit_code = EXIT_MANIFEST


class DistributionPartialError(DistributionError):
    """Metadata-only staging is incomplete by design; never reported as complete."""

    exit_code = 2
