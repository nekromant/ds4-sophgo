#!/usr/bin/env python3
"""Hardware-free TPU runtime and CLI tests.

The GGUF and bmodel paths are supplied through the environment so the suite
never commits multi-GB artifacts:

  DS4_TPU_TEST_GGUF=gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.sparse.gguf
  DS4_TPU_TEST_BMODEL=/path/to/valid.bmodel
  DS4_TPU_TEST_TRUNCATED_BMODEL=/path/to/truncated.bmodel

Without them the artifact tests print SKIP and return success.  HTTP/API/SSE/
tool tests need generated tokens, which require a real Sophgo device and the
bmodel executor; they are skipped until hardware exists.
"""

import os
from pathlib import Path
import subprocess
import sys

DS4 = os.environ.get("DS4_BIN", "./ds4")
DS4_SERVER = os.environ.get("DS4_SERVER_BIN", "./ds4-server")


def run(args):
    return subprocess.run(args, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=300)


def fail(proc, what):
    print(f"FAIL: {what}")
    print(proc.stdout)
    sys.exit(1)


def env_file(name, what):
    value = os.environ.get(name)
    if not value:
        print(f"SKIP: set {name} to {what}")
        return None
    path = Path(value)
    if not path.exists():
        print(f"SKIP: {name}={value} does not exist")
        return None
    return str(path)


def test_cli_startup_errors():
    """These checks fail during option validation, before loading a model."""
    cases = [
        ([DS4, "--tpu", "-m", "missing.gguf"], "--bmodel"),
        ([DS4, "--bmodel", "missing.bmodel", "-m", "missing.gguf"], "requires --tpu"),
        ([DS4_SERVER, "--tpu", "-m", "missing.gguf"], "--bmodel"),
        ([DS4_SERVER, "--bmodel", "missing.bmodel", "-m", "missing.gguf"], "requires --tpu"),
    ]
    for args, needle in cases:
        proc = run(args)
        if proc.returncode == 0 or needle not in proc.stdout:
            fail(proc, f"{args} should fail with {needle!r}")

    for flag in ("--tpu-stub", "--tpu-stub-text", "--tpu-stub-delay-ms"):
        proc = run([DS4, flag])
        if proc.returncode == 0 or "unknown option" not in proc.stdout:
            fail(proc, f"{flag} should be rejected as an unknown option")
    print("PASS: TPU CLI rejects a missing bmodel, a stray bmodel, and removed stub flags")


def test_inspect_without_bmodel(gguf):
    proc = run([DS4, "-m", gguf, "--inspect", "--tpu"])
    if proc.returncode != 0:
        fail(proc, "inspect without a bmodel should succeed")
    for needle in ("TPU runtime:", "TPU devices:", "TPU bmodel: not provided"):
        if needle not in proc.stdout:
            fail(proc, f"inspect output is missing {needle!r}")
    print("PASS: inspect reports runtime and device count without a bmodel")


def test_inspect_valid(gguf, bmodel):
    proc = run([DS4, "-m", gguf, "--inspect", "--tpu", "--bmodel", bmodel])
    if proc.returncode != 0:
        fail(proc, "inspect of a valid bmodel should exit 0")
    for needle in ("TPU runtime:", "TPU devices:", "TPU bmodel memory:",
                   "instruction=", "neuron=", "coeff="):
        if needle not in proc.stdout:
            fail(proc, f"inspect output is missing {needle!r}")
    print("PASS: inspect parses a valid bmodel and reports memory sizes")
    return proc.stdout


def test_truncated(gguf, truncated):
    proc = run([DS4, "-m", gguf, "--inspect", "--tpu", "--bmodel", truncated])
    if proc.returncode == 0:
        fail(proc, "truncated bmodel should not parse")
    text = proc.stdout.lower()
    if "invalid bmodel" not in text and "broken" not in text:
        fail(proc, "truncated bmodel error is not actionable")
    for crash in ("segmentation fault", "core dumped", "aborted"):
        if crash in text:
            fail(proc, f"truncated bmodel produced {crash!r}")
    print("PASS: truncated bmodel is rejected cleanly without a crash")


def test_no_device(gguf, bmodel, inspect_output):
    if "TPU devices: 0" not in inspect_output:
        print("SKIP: a Sophgo device is present; the no-device startup check is hardware-specific")
        return

    for binary in (DS4, DS4_SERVER):
        args = [binary, "-m", gguf, "--tpu", "--bmodel", bmodel]
        if binary == DS4:
            args += ["-p", "hello", "--temp", "0"]
        else:
            args += ["--host", "127.0.0.1", "--port", "65535"]
        proc = run(args)
        if proc.returncode == 0:
            fail(proc, f"{binary} started without a Sophgo device")
        if "no sophgo device" not in proc.stdout.lower():
            fail(proc, f"{binary} did not distinguish a missing device")
    print("PASS: normal TPU startup fails honestly and does not serve without a device")


def main():
    test_cli_startup_errors()

    gguf = env_file("DS4_TPU_TEST_GGUF", "a Qwen4 GGUF config/tokenizer fixture")
    bmodel = env_file("DS4_TPU_TEST_BMODEL", "a valid bmodel artifact")
    truncated = env_file("DS4_TPU_TEST_TRUNCATED_BMODEL", "a truncated bmodel artifact")

    if gguf:
        test_inspect_without_bmodel(gguf)
    if gguf and bmodel:
        inspect_output = test_inspect_valid(gguf, bmodel)
        test_no_device(gguf, bmodel, inspect_output)
    if gguf and truncated:
        test_truncated(gguf, truncated)

    print("SKIP: TPU HTTP/API/SSE/tool tests require a real Sophgo device and the bmodel executor")
    print("test_tpu_bmodel_cli: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
