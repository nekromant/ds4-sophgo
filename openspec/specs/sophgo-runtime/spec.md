# sophgo-runtime Specification

## Purpose

Define the vendored Sophgo libsophon runtime, its build/link guarantees, bmodel artifact parsing, device probing, clean failure behavior, and the internal runtime boundary that keeps bmrt replaceable by a future tpuv7 runtime.

## Requirements

### Requirement: Vendored Sophgo runtime is complete and provenance is recorded

The repository SHALL contain a tracked, self-contained Sophgo runtime under `tpu/vendor/libsophon/` with the ABI headers, the x86-64 PCIe and aarch64 SoC `libbmrt`/`libbmlib` binaries, an Apache-2.0 license, and a README recording the runtime version, source, and ABI assumptions.

#### Scenario: Vendor tree is complete

- **WHEN** the change is applied on a machine with no system libsophon installation
- **THEN** `tpu/vendor/libsophon/include` contains the headers needed to compile the runtime layer
- **AND** `lib/x86_64` and `lib/aarch64` contain `libbmrt` and `libbmlib`
- **AND** the license and provenance README are present

#### Scenario: Reference tree is not a build dependency

- **WHEN** the repository is built from a clean checkout without `reference/`
- **THEN** `make tpu` still compiles and links
- **AND** no build rule reads headers or libraries from `reference/`

### Requirement: TPU build links the vendored runtime and stays isolated

`make tpu` SHALL link the vendored runtime into `ds4` and `ds4-server` with an executable-relative rpath, and SHALL NOT require CUDA, Metal, ROCm, a system libsophon installation, or a device.

#### Scenario: Binaries carry the runtime dependency

- **WHEN** `make tpu` completes
- **THEN** `ds4` and `ds4-server` have `DT_NEEDED` entries for `libbmrt` and `libbmlib`
- **AND** the loader resolves both through the vendored `$ORIGIN` rpath
- **AND** a link-check test can find `bmrt_get_bmodel_info`, `bm_dev_getcount`, and `bmrt_load_bmodel` in the executable’s dynamic symbols

#### Scenario: Existing builds are unaffected

- **WHEN** `make` or `make cpu` is run
- **THEN** the TPU runtime objects and `DS4_ENABLE_TPU` branches are not compiled into those binaries
- **AND** the existing Metal, CUDA, ROCm, and CPU behavior is unchanged

#### Scenario: Unsupported host is rejected clearly

- **WHEN** `make tpu` is run on a host architecture other than x86-64 or aarch64
- **THEN** the build fails with a clear supported-architecture message
- **AND** it does not silently link the wrong runtime

### Requirement: Runtime version and device count are observable

The runtime layer SHALL report the libbmrt version and the number of Sophgo devices, and device absence SHALL be a clean result rather than a crash.

#### Scenario: No device is reported cleanly

- **WHEN** the runtime layer queries device count on a host with no Sophgo driver or device
- **THEN** it reports that no device is available
- **AND** the process continues or exits with a clear diagnostic
- **AND** no core dump or uncaught exception occurs

#### Scenario: Device count is reported

- **WHEN** one or more devices are present
- **THEN** the runtime layer reports the discovered count
- **AND** the first device can be selected for a subsequent load probe

### Requirement: Bmodel parsing works without a device

The runtime layer SHALL parse a bmodel with `bmrt_get_bmodel_info` without opening a device, and SHALL report the instruction, variable-instruction, neuron, coefficient, and I/O memory sizes.

#### Scenario: Valid bmodel parses without a device

- **WHEN** `--inspect --tpu --bmodel FILE` is run on a host with no device
- **THEN** the valid bmodel is parsed
- **AND** its memory sizes are printed
- **AND** the command exits successfully

#### Scenario: Missing or malformed bmodel fails cleanly

- **WHEN** the bmodel path is missing, empty, garbage, or truncated
- **THEN** the runtime layer returns an actionable error
- **AND** the process does not abort or dump core
- **AND** the error identifies the artifact as invalid

### Requirement: Bmodel load and net enumeration are available for a device

When a device is available, the runtime layer SHALL create the bmrt runtime, load the bmodel onto the device, enumerate its nets, and release the runtime and device handle on close.

#### Scenario: Load and enumerate on a device

- **WHEN** a valid bmodel is opened with a device present
- **THEN** the runtime creates the bmrt handle, loads the bmodel, and reports the net count and names
- **AND** the command does not run inference

#### Scenario: Device load failure is actionable

- **WHEN** the device cannot allocate or load the bmodel
- **THEN** the failure is reported with a clear diagnostic
- **AND** the device handle and bmrt state are released

### Requirement: Runtime boundary keeps bmrt replaceable

All libbmrt and libbmlib calls SHALL be confined to the TPU runtime layer behind the internal C ABI. The engine and host layers MUST NOT include bmrt headers directly, so a future tpuv7 runtime can replace the implementation without changing `ds4.h` or the engine/session contract.

#### Scenario: Engine does not depend on bmrt types

- **WHEN** the TPU engine is compiled
- **THEN** it uses only the internal C runtime interface
- **AND** it does not include `bmdef.h`, `bmlib_runtime.h`, or `bmruntime_interface.h`

#### Scenario: Runtime implementation can be swapped

- **WHEN** a different Sophgo runtime family is required
- **THEN** the replacement is confined to the runtime layer
- **AND** the host, engine, and public ABI remain unchanged

### Requirement: Hardware driver is a runtime prerequisite, not a build dependency

Building and linking the TPU binaries SHALL NOT require the Sophgo kernel driver. Device access SHALL require the driver, and a missing or unusable device SHALL produce an error that names the device or driver problem.

#### Scenario: Build succeeds without the driver

- **WHEN** the Sophgo driver is not installed
- **THEN** `make tpu` still builds and links
- **AND** `--inspect` can still parse a bmodel

#### Scenario: Missing device is actionable

- **WHEN** a normal `--tpu --bmodel FILE` is started without a usable device
- **THEN** startup fails with an error that distinguishes “no Sophgo device” from an invalid bmodel
- **AND** the server does not start in a partially working state
