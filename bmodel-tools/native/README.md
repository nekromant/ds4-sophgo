# Low-memory bmodel combine

`model_tool --combine` (upstream `tools/model_tool/bm_tool.hpp`,
`bm_combine_bmodels`) builds the complete output in a `bmodel::ModelGen`.  The
`ModelGen` constructor takes a **32-bit** `reserved_size` and does
`binary_.reserve(reserved_size)`, so a ~20 GiB output cannot be preallocated
(the value wraps at 4 GiB).  The `std::vector<uint8_t> binary_` then grows
geometrically, holding the old and new buffers at once.  On a ~30 GiB host this
OOM-kills the final Qwen3.6 8K fold (measured: exit -9 at a 7.92 GB accumulator).

This directory contains a small **file-backed allocator shim**.  It does not
modify or rebuild `tpu_mlir`; it interposes `malloc`/`calloc`/`realloc`/`free`
for large allocations and places the memory in an unlinked, sparse file with
`MAP_SHARED`, so the kernel can write back and evict pages instead of killing
the process.  Small allocations use glibc directly.

Build:

```bash
bmodel-tools/native/build.sh
# or, inside the compiler container:
g++ -O2 -std=c++17 -fPIC -shared -pthread \
  native/file_backed_malloc.cpp -o out/native/libfile_backed_malloc.so -ldl
```

Use:

```bash
LD_PRELOAD=$PWD/out/native/libfile_backed_malloc.so \
FILE_BACKED_MALLOC_DIR=$PWD/out/combine-tmp \
FILE_BACKED_MALLOC_THRESHOLD=1048576 \
model_tool --combine accum.bmodel layer_12.bmodel -o next.bmodel
```

`FILE_BACKED_MALLOC_THRESHOLD` defaults to 32 MiB; 1 MiB is a good setting for
the final ~20 GiB fold.  The shim removes each temp file immediately after
`mmap`, so the space is held only until the mapping is released.  The disk peak
is the input artifacts plus the file-backed output buffer plus the final output.

For a full fold, `scripts/combine_tree.py` hard-links the layer bmodels into a
preservation directory and folds them in a balanced tree (instead of a linear
accumulator), keeping the peak at roughly one level of inputs plus outputs.  It
runs every combine under the shim.

Measured on the M2 host: a 7.92 GB accumulator + 0.5 GB layer combined into an
8.42 GB accumulator in 299 s with a peak RSS of 11.6 GB (the stock tool was
OOM-killed at the same point without the shim).

This is an integration/recovery helper, not a fourth public CLI mode.  It does
not change the bmodel format and the output is verified with the normal
`model_tool --info`/`--print`.
