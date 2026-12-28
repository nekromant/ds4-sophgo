#!/usr/bin/env python3
"""Low-memory tree combine for already-compiled per-layer bmodels.

The upstream ``model_tool --combine`` keeps the whole output binary in a
``std::vector``.  ``ModelGen``'s reserve argument is 32-bit, so a ~20 GiB output
cannot be preallocated and the geometric vector growth reallocates the old and
new buffers.  This helper:

1. hard-links (or copies) the input layer bmodels into a preservation directory
   so the originals survive the combine;
2. folds the layer bmodels in a balanced tree, deleting only working inputs, so
   the peak is a level's inputs plus its outputs rather than all inputs plus the
   final artifact;
3. optionally runs each ``model_tool`` call under ``LD_PRELOAD`` of the
   file-backed allocator shim, which keeps the large output buffer pageable
   instead of resident.

It is an integration/recovery helper, not a fourth public CLI mode.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _combine(
    model_tool: Path,
    inputs: list[Path],
    output: Path,
    *,
    env: dict[str, str],
    timeout: int | None,
) -> dict[str, object]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    argv = [str(model_tool), "--combine", *[str(path) for path in inputs], "-o", str(output)]
    started = time.monotonic()
    completed = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=timeout,
    )
    elapsed = time.monotonic() - started
    text = (completed.stdout or "") + (completed.stderr or "")
    if completed.returncode != 0 or not output.is_file():
        raise RuntimeError(
            f"model_tool --combine failed (rc={completed.returncode}) for "
            f"{[path.name for path in inputs]}:\n{text[-4000:]}"
        )
    return {
        "inputs": [path.name for path in inputs],
        "input_bytes": sum(_size(path) for path in inputs),
        "output": output.name,
        "output_bytes": _size(output),
        "elapsed_s": round(elapsed, 3),
    }


def _preserve_layer(path: Path, preserve_dir: Path) -> Path:
    preserve_dir.mkdir(parents=True, exist_ok=True)
    destination = preserve_dir / path.name
    if destination.exists():
        return destination
    try:
        os.link(path, destination)
    except OSError:
        shutil.copy2(path, destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-tool", required=True, help="model_tool binary")
    parser.add_argument("--accum", help="existing accumulator bmodel (kept aside)")
    parser.add_argument("--layers-dir", required=True, help="directory of layer_*.bmodel")
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--output", required=True, help="final model.bmodel path")
    parser.add_argument("--work-dir", required=True, help="tree intermediate directory")
    parser.add_argument(
        "--preserve-dir",
        help="hard-link/copy the original layer bmodels here (recommended)",
    )
    parser.add_argument("--shim", help="file-backed allocator LD_PRELOAD library")
    parser.add_argument(
        "--tmp-dir", help="directory for the shim's unlinked file-backed mappings"
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=1024 * 1024,
        help="shim threshold in bytes (default 1 MiB)",
    )
    parser.add_argument("--timeout", type=int, default=0, help="per-combine timeout seconds")
    parser.add_argument("--summary", help="write a machine-readable summary here")
    parser.add_argument("--keep-working", action="store_true")
    args = parser.parse_args(argv)

    model_tool = Path(args.model_tool)
    layers_dir = Path(args.layers_dir)
    work_dir = Path(args.work_dir)
    output = Path(args.output)
    work_dir.mkdir(parents=True, exist_ok=True)

    layers = sorted(
        (
            path
            for path in layers_dir.glob("layer_*.bmodel")
            if path.name.startswith("layer_")
            and path.name[len("layer_") : -len(".bmodel")].isdigit()
        ),
        key=lambda path: int(path.name[len("layer_") : -len(".bmodel")]),
    )
    layers = [
        path
        for path in layers
        if int(path.name[len("layer_") : -len(".bmodel")]) >= args.start_layer
    ]
    if not layers:
        print(f"no layer bmodels >= {args.start_layer} in {layers_dir}", file=sys.stderr)
        return 2

    env = dict(os.environ)
    if args.shim:
        env["LD_PRELOAD"] = str(Path(args.shim).resolve())
        env["FILE_BACKED_MALLOC_DIR"] = str(
            Path(args.tmp_dir or work_dir / "tmp").resolve()
        )
        env["FILE_BACKED_MALLOC_THRESHOLD"] = str(args.threshold)
        Path(env["FILE_BACKED_MALLOC_DIR"]).mkdir(parents=True, exist_ok=True)

    if args.preserve_dir:
        preserve_dir = Path(args.preserve_dir)
        for path in layers:
            _preserve_layer(path, preserve_dir)
        print(f"preserved {len(layers)} layer bmodels in {preserve_dir}", flush=True)

    summary: dict[str, object] = {
        "model_tool": str(model_tool),
        "accum": str(args.accum) if args.accum else None,
        "layers": len(layers),
        "shim": str(args.shim) if args.shim else None,
        "threshold_bytes": args.threshold if args.shim else None,
        "levels": [],
        "final": None,
    }

    current = list(layers)
    level = 0
    while len(current) > 1:
        next_level: list[Path] = []
        records: list[dict[str, object]] = []
        for index in range(0, len(current), 2):
            if index + 1 >= len(current):
                next_level.append(current[index])
                continue
            left, right = current[index], current[index + 1]
            destination = work_dir / f"level{level}_{index // 2}.bmodel"
            print(
                f"level {level}: combine {left.name} + {right.name} -> {destination.name}",
                flush=True,
            )
            record = _combine(
                model_tool,
                [left, right],
                destination,
                env=env,
                timeout=args.timeout or None,
            )
            records.append(record)
            next_level.append(destination)
            if not args.keep_working:
                for path in (left, right):
                    try:
                        path.unlink()
                    except OSError:
                        pass
        summary["levels"].append({"level": level, "combines": records})
        current = next_level
        level += 1

    accumulator = Path(args.accum) if args.accum else None
    if accumulator is None:
        final_source = current[0]
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(final_source, output)
        final_record = {
            "source": final_source.name,
            "output_bytes": _size(output),
        }
    else:
        print(f"final: combine {accumulator.name} + {current[0].name} -> {output.name}")
        final_record = _combine(
            model_tool,
            [accumulator, current[0]],
            output,
            env=env,
            timeout=args.timeout or None,
        )
        if not args.keep_working:
            for path in (accumulator, current[0]):
                try:
                    path.unlink()
                except OSError:
                    pass
    summary["final"] = final_record

    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"final artifact: {output} ({_size(output)} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
