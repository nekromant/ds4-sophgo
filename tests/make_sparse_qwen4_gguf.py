#!/usr/bin/env python3
"""Create a sparse, tokenizer/config-only Qwen4 GGUF fixture from a real GGUF.

The TPU stub only reads GGUF metadata, vocabulary, chat/template and tensor
directory information.  It never uploads tensor data, so a sparse file with
the real metadata prefix and zero-filled tensor data is enough for the server
contract suite.

Usage:

  # from a local full GGUF
  python3 tests/make_sparse_qwen4_gguf.py \
      --source /path/to/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf \
      --output gguf/Qwen4.sparse.gguf

  # from the public HF file without downloading tensor data
  python3 tests/make_sparse_qwen4_gguf.py \
      --url https://huggingface.co/antirez/qwen4-35b-a3b-gguf/resolve/main/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf \
      --output gguf/Qwen4.sparse.gguf

The output has the full GGUF file size so tensor bounds checks pass, but only
the metadata prefix is allocated; the rest is a sparse hole.
"""

import argparse
import os
import struct
import sys
import urllib.request

DEFAULT_CHUNK = 64 << 20


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, n):
        if self.pos + n > len(self.data):
            raise EOFError("GGUF metadata prefix is too small")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out


def read_str(r):
    n, = struct.unpack("<Q", r.read(8))
    return r.read(n).decode("utf-8", "replace")


def read_val(r, t):
    if t == 0: return struct.unpack("<B", r.read(1))[0]
    if t == 1: return struct.unpack("<b", r.read(1))[0]
    if t == 2: return struct.unpack("<H", r.read(2))[0]
    if t == 3: return struct.unpack("<h", r.read(2))[0]
    if t == 4: return struct.unpack("<I", r.read(4))[0]
    if t == 5: return struct.unpack("<i", r.read(4))[0]
    if t == 6: return struct.unpack("<f", r.read(4))[0]
    if t == 7: return bool(struct.unpack("<B", r.read(1))[0])
    if t == 8: return read_str(r)
    if t == 9:
        et, = struct.unpack("<I", r.read(4))
        n, = struct.unpack("<Q", r.read(8))
        for _ in range(n):
            read_val(r, et)
        return None
    if t == 10: return struct.unpack("<Q", r.read(8))[0]
    if t == 11: return struct.unpack("<q", r.read(8))[0]
    if t == 12: return struct.unpack("<d", r.read(8))[0]
    raise ValueError(f"unknown GGUF value type {t}")


def tensor_data_pos(data):
    """Parse the metadata and tensor directory; return (tensor_data_pos, alignment)."""
    r = Reader(data)
    if r.read(4) != b"GGUF":
        raise SystemExit("not a GGUF file")
    version, = struct.unpack("<I", r.read(4))
    if version not in (2, 3):
        raise SystemExit(f"unsupported GGUF version {version}")
    tensor_count, = struct.unpack("<Q", r.read(8))
    kv_count, = struct.unpack("<Q", r.read(8))
    alignment = 32
    for _ in range(kv_count):
        key = read_str(r)
        vt, = struct.unpack("<I", r.read(4))
        val = read_val(r, vt)
        if key == "general.alignment":
            alignment = int(val)
    for _ in range(tensor_count):
        read_str(r)
        n_dims, = struct.unpack("<I", r.read(4))
        r.read(8 * n_dims)
        r.read(4)  # type
        r.read(8)  # offset
    pos = r.pos
    return pos + ((alignment - (pos % alignment)) % alignment)


def fetch_prefix(url, size):
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"})
    with urllib.request.urlopen(req, timeout=120) as reply:
        if reply.status != 206:
            raise SystemExit("server ignored the Range request; refusing to download the whole GGUF")
        data = reply.read()
        content_range = reply.headers.get("Content-Range", "")
    total = None
    if "/" in content_range:
        try:
            total = int(content_range.rsplit("/", 1)[1])
        except ValueError:
            pass
    return data, total


def local_prefix(path, size):
    with open(path, "rb") as f:
        return f.read(size), os.path.getsize(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="local full GGUF file")
    src.add_argument("--url", help="remote GGUF URL (Range-capable)")
    parser.add_argument("--output", required=True, help="sparse fixture path")
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK,
                        help="initial metadata bytes to fetch/read (default 64 MiB)")
    args = parser.parse_args()

    size = args.chunk
    while True:
        if args.url:
            data, total = fetch_prefix(args.url, size)
        else:
            data, total = local_prefix(args.source, size)
        try:
            pos = tensor_data_pos(data)
        except EOFError:
            if size >= (2 << 30):
                raise SystemExit("GGUF metadata prefix exceeds 2 GiB")
            size *= 2
            continue
        break

    if total is None:
        total = os.path.getsize(args.source)
    if total < pos:
        raise SystemExit("source file is smaller than its GGUF metadata")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as out:
        out.write(data[:pos])
    os.truncate(args.output, total)
    actual = os.path.getsize(args.output)
    if actual != total:
        raise SystemExit(f"failed to create sparse file: {actual} != {total}")
    print(f"{args.output}: metadata {pos} bytes, sparse size {total} bytes "
          f"({total / (1 << 30):.2f} GiB)")


if __name__ == "__main__":
    main()
