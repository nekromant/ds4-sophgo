# Testing and Development

[README](../README.md)

Read [CONTRIBUTING.md](../CONTRIBUTING.md) before proposing an inference change.
The [release QA guide](../QA_BEFORE_RELEASES.md) defines the hardware matrix,
checkpoint-matched quality tests, long-context agent tasks, and speed checks.
It also records which checks were not completed. A smoke test is not full QA.

## Focused checks

Model-free checks include:

```sh
make ds4_test ds4_agent_test test-session-state
./ds4_test --server
./ds4_agent_test
```

On Metal, small GPU tensor tests are available without loading a full GGUF:

```sh
make tests/test_session_state_gpu tests/test_glm53_kda tests/test_mxfp4_metal
./tests/test_session_state_gpu
./tests/test_glm53_kda
./tests/test_mxfp4_metal
```

`make test` also includes model-backed tests. Select the right GGUF and ensure
that it fits before running it; do not accidentally load a large model on a
single device during multi-GPU QA. ROCm has `make test-rocm`.

Official-vector tests must use continuations from the same checkpoint as the
GGUF. Flash 0731 and Vision Experimental are not interchangeable fixtures.
See [test vectors](../tests/test-vectors/README.md) and
[quality scoring](../gguf-tools/quality-testing/README.md).

## Investigating output

```sh
./ds4 --dump-tokens -p "..."
./ds4 --dump-logprobs /tmp/out.json --logprobs-top-k 20 --temp 0 -p "..."
./ds4 --dump-logits /tmp/logits.json --nothink --prompt-file prompt.txt
./ds4-server --trace /tmp/ds4-trace.txt
```

Token dumps catch template differences without inference. Logits and
continuations help distinguish sampling changes from graph errors. Server
traces include cache and tool-parser decisions. Keep traces private when they
contain real conversations.

## Tools and source references

- [GGUF conversion and quantization](../gguf-tools/README.md)
- [Imatrix collection](../gguf-tools/imatrix/README.md) and
  [calibration corpus](../gguf-tools/imatrix/dataset/README.md)
- [Steering vectors](../dir-steering/README.md)
- [Benchmark scripts and charts](../speed-bench/README.md)
- [Evaluation data and licenses](../EVAL_DATA.md)
- [Session payload implementation](../ds4.c) and
  [cache header definitions](../ds4_kvstore.h)
- [Pipeline protocol](../ds4_distributed.c) and [TP protocol](../ds4_tp.c)

For changes to state handling, cover rewind/replay, save/load, images, and
multiple sessions as well as a fresh prompt. For distributed changes, exercise
both ranks and failures; a local command-parser test is not physical TP QA.

## Sophgo TPU stub

`make test-tpu-stub` builds `./ds4-server` and runs the standalone TPU module
test plus the startup-failure contract checks. It never changes the default
`make test`.

```sh
make test-tpu-stub
# optional HTTP contract suite against a local Qwen4 GGUF:
DS4_TPU_TEST_GGUF=/path/to/qwen4.gguf make test-tpu-stub
```

`make test-tpu-build` re-runs `make`, `make cpu`, and `make tpu` as a build
regression.

`tests/make_sparse_qwen4_gguf.py` builds the sparse/tokenizer-only Qwen4 GGUF
fixture for CI. It fetches only the real metadata/tokenizer prefix with an HTTP
Range request and truncates the tensor body to a sparse hole, so the full
61.7 GiB model never lands on disk:

```sh
make qwen4-sparse-fixture
DS4_TPU_TEST_GGUF=gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.sparse.gguf make test-tpu-stub
```

The TPU stub never reads tensor data; the fixture exists only to provide the
Qwen4 tokenizer, chat template, aliases and tensor directory.
