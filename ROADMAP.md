# ROADMAP — Qwen4-35B-A3B on Sophgo SC7 HP75-I

Status: **plan settled — ds4 B lane; pre-implementation**  
Last updated: 2026-12-27  
Constraint: **public software only. No Sophgo vendor support, SDK drops, or private branches.**  
Primary goal: an **OpenAI-compatible API server** with real tool calling, plus a **KLD/eval harness** against the original model.

---

## 1. Executive summary

The model is **`ukisai/Swift-Qwen4-35B-A3B`**, a Qwen4-MoE derivative. It is not the same architecture as Qwen3.6-35B-A3B, although the MoE skeleton is similar. Qwen4 adds hyper-connections, a hashed n-gram embedding table (PLE), and a QSA sparse-attention indexer.

Verdict:

- **256K context: feasible** on a 48 GB card with int4 weights and careful memory planning.
- **512K context: likely the sweet spot** for 48 GB, but requires host-offloading the n-gram table and/or int8 KV.
- **1M context: stretch**, requires both levers and substantial QSA/prefill work.
- **Tensor parallelism: not viable out of the box.** Public TPU-MLIR has no Qwen4 converter and no MoE TP. With 3 × 16 GB, TP=3 is also numerically terrible. **Pipeline parallelism (PP=3) is the sane public-stack path. TP=4 is a long-term option only if a fourth 16 GB device is available.**
- **This is a compiler/runtime program, not a model deployment.** Rough effort to a solid 512K serving stack: **75–85 person-weeks** (≈6–7 months with 3 engineers). MVP (8K/32K, API, tools, KLD): **35–45 person-weeks**.

- **Serving stack is settled: use ds4 as the base (B lane).** Fork `antirez/ds4`'s MIT server/agent (OpenAI Chat, Responses, Anthropic, SSE, tools, reasoning, sessions) and keep the existing public `ds4_engine`/`ds4_session` C ABI. Sophgo TPU work is an **internal execution module** behind that boundary (`tpu/`), not a replacement adapter. The deterministic stub is retired: the pre-hardware step vendors the public libsophon runtime, parses and loads a real bmodel, probes the device, and fails honestly without one. The bmodel executor is the next step. Strata is the Qwen4 algorithm/memory reference, not the serving base. Python is only for the compiler and offline KLD/eval tooling.

The API server and KLD harness are not blocked on Qwen4. Build them first against a mock engine and the publicly supported **Qwen3.6-35B-A3B** bmodel.

---

## 2. Hardware target and unknowns

### Known / stated

- Card: **Sophgo SC7 HP75-I**
- Memory: **48 GB LPDDR4X, 384-bit**
- Compute: **192 TOPS**
- Power: **75 W**, passive cooling
- Interface: PCIe

### Working assumption

The 192 TOPS / 48 GB / 384-bit combination most closely matches **3 × CV84X6 dies**:

- CV84X6 per chip: 64 TOPS INT8/FP8, 128 TOPS FP4, 32 TFLOPS BF16, 128-bit LPDDR4X/5X, up to 64 GB, 153 GB/s.
- 3 chips: 192 TOPS INT8, 48 GB, 384-bit, 3 × 16 GB, 3 × 51.2 GB/s = ~153.6 GB/s aggregate.

Public SC7 products for comparison:

- **SC7 HP75-2**: 2 × BM1684X, 32 GB, 256-bit, 64 TOPS, 75 W.
- **SC7 FP150**: 6 × BM1684X, 96 GB, 768-bit, 154 TOPS, 150 W.

The public SC7 HP75-I details are not on the public site, so this must be verified on hardware.

### Decisive open questions

1. Does the card expose **one unified 48 GB device** or **three separate 16 GB devices**?
2. Can a single die access the **full 384-bit / 153 GB/s**, or only its local 128-bit / 51.2 GB/s?
3. What does the public driver/runtime call the chip: `cv84x6`, `bm1684x`, `sc7`, or an internal alias?
4. Is 192 TOPS **INT8** or FP4? (CV84X6: 64 INT8 / 128 FP4 per chip.)
5. Is the 75 W passive cooler adequate for sustained inference?

These determine whether the public `cv84x6` or `bm1684x` targets are usable, and whether PP stages are bandwidth-limited per die.

---

## 3. Model analysis

### Identity

- HF: `ukisai/Swift-Qwen4-35B-A3B`
- Base: `Qwen/Qwen4-35B-A3B`
- Architecture: `Qwen4MoeForConditionalGeneration`, model type `qwen4_moe`
- Gated model; HF access required.
- Tokenizer: tiktoken-based (`tiktoken.model`, `encoding_qwen4.py`, `tokenization_qwen4.py`), not the older Qwen sentencepiece/BPE path.
- Multimodal: 27-block ViT, optional for text-only work.

### Core dimensions

| Item | Value |
|---|---:|
| Hidden size | 2048 |
| Layers | 40 |
| Layer pattern | 30 linear attention + 10 full/indexed attention (3:1) |
| Attention heads | 16 |
| KV heads | 2 |
| Head dim | 256 |
| Experts | 256, top-8 |
| MoE intermediate | 512 |
| Shared expert intermediate | 512 |
| Vocab | 248,320 |
| Max positions | 1,048,576 |
| RoPE | theta 10M, partial rotary 0.25; **no YaRN block** |
| Hyper-connections | 4 streams, low-rank 256 |
| N-gram / PLE | 16 heads, head dim 128, base vocab 10M, only at layer 2 |
| QSA indexer | 4 query heads, 1 KV head, head dim 128, budget 2048, compress ratio 4 |
| MTP | 1 hybrid layer |

### Parameter and memory budget

| Component | Params | BF16 | int4 |
|---|---:|---:|---:|
| Main transformer | ~34.7 B | ~69 GB | ~17.3 GB |
| N-gram table | ~20.5 B | ~41 GB | ~10.3 GB |
| Embed + LM head | ~1.0 B | ~2 GB | ~0.5–1 GB |
| Vision (optional) | ~0.6 B | ~1.2 GB | ~0.6 GB |
| MTP (optional) | ~0.8 B | ~1.6 GB | ~0.4 GB |
| **Stored total** | **~55 B** | **~112–114 GB** | **~29–32 GB** |
| **Active per token** | **~2.95 B** | — | **~1.5 GB ideal** |

The “35B A3B” label excludes the huge sparse n-gram lookup table. The table is lookup-only, not compute.

### KV and state

- KV: **20 KB/token** (10 full-attention layers × 2 KV heads × 256 dim × K/V × BF16).
- 256K: **5.1 GB**
- 512K: **10.2 GB**
- 1M: **20.5 GB**
- Linear-attention recurrent state: **~63 MB**, fixed per sequence.
- QSA compressed indexer KV: negligible (64 B/token equivalent).
- **QSA caps decode attention at ~2048 tokens/query**, so decode attention traffic does not grow with context. KV storage grows; decode read traffic does not.

### Why 512K is the memory sweet spot

| Context | KV | int4 model + KV + workspace | Fits 48 GB? | Levers needed |
|---:|---:|---:|---|---|
| 256K | 5.1 GB | ~39–42 GB | Comfortable | None |
| **512K** | **10.2 GB** | **~44–47 GB** | **Tight** | One: host n-gram **or** int8 KV |
| 1M | 20.5 GB | ~54–57 GB | No | Both: host n-gram + int8 KV |

Host-offloading the n-gram table in **BF16** is preferred over int4-on-device: saves ~10 GB device memory and preserves accuracy; gather is only ~4 KB/token.

---

## 4. Public software landscape

### What exists publicly

- **TPU-MLIR master** supports `qwen3_5_moe` via `Qwen3_5Converter`:
  - fused MoE, linear attention, W4/W8, dynamic shapes, history KV, PP.
  - Chip choices include `bm1684x`, `bm1688`, `cv186x`, `bm1690`, `cv84x6`.
  - **No `qwen4_moe` support.**
- **LLM-TPU main** has:
  - prebuilt Qwen3.6-35B-A3B bmodel for **CV84X6 4-core** (~20.5 GB);
  - prebuilt Qwen3.5/3.6-35B-A3B **BM1684X 7-device PP** bmodels;
  - `cpp_demo_pp` pipeline-parallel runtime with round-robin device assignment;
  - Qwen3.5 TP demos for dense models only.
- **TPU-MLIR `Qwen3_5TPConverter`** explicitly raises `NotImplementedError` for MoE TP. Dense TP exists; MoE TP does not.
- **HF** has:
  - `ukisai/Swift-Qwen4-35B-A3B` BF16;
  - `Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound` (Qwen3.6, not Qwen4);
  - Qwen4 GGUF/MLX variants, useful for reference/functional tests but not TPU.

### Public bmodels of interest

| Artifact | Target | Size | Use |
|---|---|---:|---|
| `qwen3.6-35b-a3b-int4-autoround_..._cv84x6_4core_dynamic_20261027.bmodel` | CV84X6 4-core | 20.5 GB | Qwen3.6 baseline |
| `qwen3.5-35b-a3b-..._bm1684x_7dev_history_dynamic_..._pp.tar` | BM1684X 7-dev | 20.9 GB | PP scaffolding |
| `qwen3.6-35b-a3b-int4-mixed-..._bm1684x_7dev_history_dynamic_..._pp.tar` | BM1684X 7-dev | 21.3 GB | PP scaffolding |
| `qwen3.5-35b-a3b-..._bm1684x_7dev_dynamic_20260611/` | BM1684X 7-dev | 5 × 3.55 GB + 1.92 + 1.02 GB | PP component layout reference |

### Public-only implications

- No vendor Qwen4/SC7 backend. We must implement Qwen4 lowering in public TPU-MLIR.
- If the card requires a non-public SC7 runtime/bmodel format, we are blocked. Fallback: use public `cv84x6` or `bm1684x` targets and multi-device PP, assuming the card is compatible.
- No vendor help for QSA, PLE, hyper-connections, or multi-device scheduling. Everything must be derived from public code, HF modeling code, and our own tests.
- The `tpuv7` runtime present in public TPU-MLIR is not a Qwen4 compiler backend; treat it as an investigation item, not a dependency.

---

## 5. Parallelism decision

### TP=3 is a dead end

| Tensor | Size | /3 |
|---|---:|---:|
| Q heads | 16 | 5.33 ✗ |
| KV heads | 2 | 0.67 ✗ |
| Linear K heads | 16 | 5.33 ✗ |
| Linear V heads | 32 | 10.67 ✗ |
| Experts | 256 | 85.33 ✗ |
| Vocab | 248,320 | 82,773.3 ✗ |
| N-gram heads | 16 | 5.33 ✗ |
| HC streams | 4 | 1.33 ✗ |

**Decision: do not target TP=3.**

### Viable layouts

| Layout | Devices | Decode | Notes |
|---|---:|---|---|
| **PP=3** | 3 × 16 GB | 6–10 tok/s (per-die BW) / 18–25 (unified BW) | Recommended public path; MoE stays intact per stage |
| **TP=4** | 4 × 16 GB | 20–25 tok/s | Natural TP degree; requires MoE TP/EP implementation |
| TP=2 | 2 × 16 GB | 12–18 tok/s | Memory marginal; 1M no |
| Single unified 12-core | 1 device, 48 GB | 18–25 tok/s | Best if firmware exposes unified memory/bandwidth |

### PP layout sketch (3 stages)

```
stage 0: embed + layers 0–12 + PLE/ngram host-offload
stage 1: layers 13–26
stage 2: layers 27–39 + lm_head
```

- Keep each stage's full-attention layers balanced.
- Put PLE layer 2 on a lightly loaded stage, or host-offload the n-gram table.
- At 512K, stage KV for 3–4 FA layers is ~2–4 GB BF16; fits with headroom.
- At 1M, int8 KV is effectively required.

---

## 6. Performance estimates

Rough roofline, ±2×. Assumes text-only, int4 main, BF16 host n-gram, 60–75% bandwidth efficiency, 20–35% compute MFU.

### Assumptions

| Item | Value |
|---|---:|
| Per-device bandwidth | 51.2 GB/s peak |
| Aggregate bandwidth | 153.6 GB/s |
| Per-device compute | 64 TOPS INT8 |
| Aggregate compute | 192 TOPS INT8 |
| Effective weight traffic/token | ~3.5–5.0 GB |
| Prefill compute | ~8–10 GFLOP/token |

### Decode

| Path | Estimate |
|---|---:|
| PP=3, per-die bandwidth | **6–10 tok/s** |
| PP=3, unified bandwidth | **18–25 tok/s** |
| TP=4 (4 devices) | **20–25 tok/s** |
| Qwen3.6 single-chip reference | ~30 tok/s |

### Prefill / TTFT

| Prompt | PP=3 separate | Unified / TP=4 |
|---:|---:|---:|
| 8K | 5–10 s | 2–4 s |
| 32K | 15–30 s | 8–15 s |
| 128K | 1–2 min | 30–60 s |
| 256K | 2–4 min | 1–2 min |
| **512K** | **4–8 min** | **2–4 min** |
| 1M | 8–16 min | 4–8 min |

QSA implementation quality can swing 512K prefill by 2–3×. Naive per-query gather is much worse than block-shared selection.

### Output length (the user-facing pain)

| Output | At 8 tok/s | At 20 tok/s |
|---:|---:|---:|
| 1K | 2 min | 50 s |
| 5K | 10 min | 4 min |
| **10K** | **21 min** | **8 min** |
| **30K** | **63 min** | **25 min** |
| 50K | 104 min | 42 min |

Qwen4 “thinks a lot.” Swift claims ~50% fewer thinking tokens than base Qwen4, but a hard task can still be a 10–30 minute generation on PP=3.

### What moves the needle

- **MTP / speculative decoding:** 1.5–2× decode if ported.
- **Prefix caching:** essential for agentic loops; makes 512K prefill one-time per session.
- **PP with concurrent requests:** throughput improves; per-stream latency stays similar. KV memory limits concurrency (512K × 2 sessions is too much).
- **QSA block sharing:** the difference between 2-minute and 10-minute 512K prefill.
- **Host n-gram BF16:** saves 10 GB device memory with negligible latency.
- **int8 KV:** halves KV memory; enables 1M/headroom; not a speed win.

---

## 7. Goals and definition of done

### Primary deliverable

An **OpenAI-compatible API server** on the card:

- `/v1/models`, `/v1/chat/completions`, `/health`, `/metrics`
- streaming SSE, reasoning/content deltas, usage
- tools / function calling with schema validation, parallel calls, tool results
- `tool_choice`, `response_format`, `reasoning_effort`, stop/seed/sampling
- OpenAI-style errors, request IDs, cancellation, timeouts
- single-request first; 2 slots at 256K; 1 slot at 512K

### Accuracy deliverable

A **KLD/eval harness** comparing the bmodel against the original BF16 model:

- mean/p95 KL, top-1/top-5 agreement, perplexity delta
- per-domain and per-context breakdown
- tool-call exact match / JSON validity
- needle/RULER long-context tests
- stored reports per commit/gate

### Release target

- **256K**: required.
- **512K**: release target if gates pass.
- **1M**: stretch, not blocking.
- **Text-only**: first release; vision optional later.

---

## 8. Milestones and gates

| Milestone | Exit criterion | Effort (pw) |
|---|---|---:|
| **M0 — Ground truth** | Card topology known; Qwen3.6 baseline measured; Qwen4 reference runs; toolchain pinned | ~8 |
| **M1 — Contract + harness** | Mock OpenAI server passes; tokenizer/chat/tool parity; KLD harness v1 | ~11 |
| **M2 — Qwen4 8K** | Text-only Qwen4 bmodel runs; **G2**; tool parser validated | ~25 |
| **M3 — 128K** | QSA long-context correctness; prefix caching; **G3** | ~9 |
| **M4 — 256K PP=3** | 3-device PP end-to-end; API + tools; **G4** | ~14 |
| **M5 — 512K** | 512K memory/prefill; API at 512K; **G5** | ~11 |
| **M6 — 1M / release** | 1M stretch; packaging, runbook, monitoring | ~7 |
| **Cross-cutting** | CI, observability, quant sensitivity, security | ~7 |
| **Total to 512K** | | **~75–85** |

With 3 engineers: ~6–7 months to 512K. With 2: ~9–11 months. With 1: ~14–18 months.

**B-lane note:** the serving/API portions of M1/M4–M6 are now executed through the ds4 base and the internal TPU execution module described in Section 22. The compiler milestones (M0, M2, M3, M5) are unchanged. Effort in Section 22 is incremental and overlaps with M1/M4–M6.

### Gates

- **G0:** ≥3 usable 16 GB devices; Qwen3.6 baseline runs. Else stop/replan.
- **G1:** tokenizer/chat-template/tool parser parity + API contract green.
- **G2 (8K):** mean KL ≤ 0.05 nats/token, p95 ≤ 0.25, top-1 ≥ 95%.
- **G3 (128K):** needle ≥ 90%; KL ≤ 1.5× G2.
- **G4 (256K):** needle ≥ 90%; tool-call exact match ≥ 90%; KL within G3 envelope.
- **G5 (512K):** needle ≥ 85%; tool-call ≥ 90%; KL ≤ 2× G2; TTFT/decode targets.

Calibrate thresholds after the first BF16 reference run, then freeze them as regression gates.

---

## 9. Work breakdown

Effort is rough person-weeks. “Done when” is the measurable exit criterion.

### Phase 0 — Ground truth (≈8 pw)

| ID | Work | Done when | Effort |
|---|---|---|---:|
| 0.1 | Card topology + microbenchmarks | Report: devices/cores, unified vs per-die memory, measured bandwidth, matmul/attention TOPS, thermal behavior | 2 |
| 0.2 | Qwen3.6-35B-A3B baseline | Public bmodel runs; TTFT/tok/s/memory at 2K/8K/32K recorded | 2 |
| 0.3 | Qwen4 reference spike (RTX 5080 + 128 GB host) | Runtime choice; first reference logits; measured memory/tok/s | 3 |
| 0.4 | Toolchain freeze | Pinned tpu-mlir/LLM-TPU commits, driver/SDK, model revision, tokenizer; reproducible container | 1 |

### Phase 1 — Contract and harness first (≈11 pw)

| ID | Work | Done when | Effort |
|---|---|---|---:|
| 1.1 | OpenAI API contract + mock server | Endpoints, SSE, errors; `openai` Python/JS clients pass | 2 |
| 1.2 | Tokenizer/chat-template parity | 1,000 prompts: token IDs and rendered prompt hashes match HF 100%; tools/reasoning covered | 3 |
| 1.3 | KLD harness v1 | Reference/target logits loader; KL mean/p95, top-1/5, perplexity; JSON/HTML report | 3 |
| 1.4 | Tool-call suite | 200 scenarios: schema validation, multi-call, streaming deltas, tool results; parser ≥99% | 2 |
| 1.5 | Performance harness | TTFT, decode, throughput, memory, thermal; per-context CSV | 1 |

### Phase 2 — Qwen4 single-device, 8K (≈25 pw)

| ID | Work | Done when | Effort |
|---|---|---|---:|
| 2.1 | Config/weight mapper + quant recipe | Every tensor mapped; int4 experts, BF16 shared/router, host-BF16 n-gram table | 3 |
| 2.2 | Hyper-connections | 4-stream residual, low-rank mix, gated residual match PyTorch | 2 |
| 2.3 | PLE / n-gram | Hash IDs, host gather, projections, conv, cache state match; gather <100 µs/token | 3 |
| 2.4 | Attention | Gated DeltaNet + gated full attention; layer cosine >0.999 | 3 |
| 2.5 | MoE | 256 experts top-8 + shared; routing parity 100%; cosine >0.999 | 2 |
| 2.6a | QSA correctness, ≤16K | Materialized QSA mask; indexer scores/top-k match; attention correct | 3 |
| 2.6b | QSA scalable, ≥128K | Block-sparse/gather attention; no giant mask; block-sharing; correctness at 128K | 6 |
| 2.7 | 8K bmodel + full logits | Text-only int4 bmodel runs; coherent; logits dump path works | 2 |
| 2.8 | KLD gate G2 | 32–64 prompts × 128 tokens; KL/top-1 report | 1 |

**Critical path:** 2.6a → 2.6b → 3.2 → 4.2/4.3 → 5.2.

### Phase 3 — 32K/128K (≈9 pw)

| ID | Work | Done when | Effort |
|---|---|---|---:|
| 3.1 | KV layout, chunked prefill, history KV, int8 KV | 32K/128K generation correct; memory measured | 3 |
| 3.2 | Long-context QSA correctness | Needle/RULER 32K/128K ≥90%; KL ≤1.5× G2 | 3 |
| 3.3 | Prefix caching | Repeated-prefix TTFT ≥5× faster; correctness preserved | 2 |
| 3.4 | 128K perf/memory | TTFT/decode targets; no thermal throttle over 30 min | 1 |

### Phase 4 — PP=3 and 256K (≈14 pw)

| ID | Work | Done when | Effort |
|---|---|---|---:|
| 4.1 | PP partitioner + memory model | 3 balanced stages; max stage <16 GB; PLE/embed/lmhead placement | 2 |
| 4.2 | PP runtime integration | Component load, device handoff, host staging, pipeline loop; 8K matches single-device | 3 |
| 4.3 | 256K PP end-to-end | 256K runs; KV distributed; QSA correct; memory high-water recorded | 4 |
| 4.4 | OpenAI API + scheduler + tools on PP | Streaming, cancellation, timeouts, tools; 1–2 slots | 3 |
| 4.5 | Gate G4 | 256K needle ≥90%; tool exact match ≥90%; KL within G3 | 2 |

### Phase 5 — 512K (≈11 pw)

| ID | Work | Done when | Effort |
|---|---|---|---:|
| 5.1 | 512K memory plan | Host-BF16 n-gram + int8 KV fits 48 GB with ≥10% headroom | 2 |
| 5.2 | QSA prefill optimization | Block-sharing/chunk tuning; 512K TTFT target met | 4 |
| 5.3 | 512K end-to-end + API | 512K chat/tools; 10K output benchmark; thermal soak | 3 |
| 5.4 | Gate G5 | 512K needle ≥85%; tool ≥90%; KL ≤2× G2 | 2 |

### Phase 6 — 1M and release (stretch, ≈7 pw)

| ID | Work | Done when | Effort |
|---|---|---|---:|
| 6.1 | 1M memory/prefill | 1M fits with host n-gram + int8 KV; needle test | 4 |
| 6.2 | Release hardening | Container/systemd, runbook, metrics, API keys/rate limits, license | 3 |

### Cross-cutting (≈7 pw)

| ID | Work | Done when | Effort |
|---|---|---|---:|
| X.1 | CI/regression | Unit, layer parity, KLD, API contract, perf smoke | 2 |
| X.2 | Observability | Metrics, stage timings, request IDs, dashboards | 1 |
| X.3 | Quantization sensitivity | Per-layer/block W4/W8; choose mixed recipe; report | 3 |
| X.4 | Security/licensing | API keys, rate limits, gated-model attribution | 1 |

---

## 10. KLD harness design

### Reference tiers

| Tier | Runtime | Purpose | Speed |
|---|---|---|---|
| R0 | BF16, 128 GB host + RTX 5080 offload/CPU | Authoritative golden logits, small set | Very slow |
| R1 | 4-bit vLLM/GGUF on RTX 5080 | Functional/tool/regression reference | Moderate |
| R2 | Cloud BF16 (optional) | One-time golden set if local is too slow | Fast |

The RTX 5080 16 GB cannot hold the full model cleanly: ~112 GB BF16, ~28–31 GB int4. It can run:
- a 4-bit functional reference with CPU offload;
- a tiny BF16 golden set with heavy offload;
- or a cloud golden run.

### Datasets

- **Short KLD:** 32–64 prompts × 128 tokens; code, math, tool call, multilingual, long doc.
- **Long KLD:** 8 prompts at 32K/128K/256K/512K; needle/RULER; selected positions.
- **Tool suite:** 200 scenarios, JSON schemas, parallel calls, invalid args, streaming.
- **Perf:** 8K/32K/128K/256K/512K; output 128/1K/10K; 1/2/4 concurrent.

### Metrics

- KL(P_ref || P_target): mean, p50/p95/p99.
- Top-1 agreement, top-5 overlap, rank correlation.
- Perplexity delta.
- Per-position, per-domain, per-context breakdown.
- Tool: JSON validity, name/argument exact match, multi-call accuracy.
- Long context: needle accuracy, RULER score.

### Method

- Teacher forcing: same prompt/prefix, compare logits at each position.
- Greedy/fixed seed for free-running top-1.
- Cache reference logits (`float16`) and compute KL in `float32`.
- Store reports under `reports/kld/<gate>/<commit>.json` + HTML.

---

## 11. API server design

### Endpoints

- `GET /v1/models`
- `POST /v1/chat/completions`
- optional `POST /v1/completions`
- `GET /health`
- `GET /metrics`

### Request features

- messages: system/user/assistant/tool
- tools + `tool_choice` (auto/none/required/specific)
- parallel tool calls
- `stream=true` SSE: role, content, `reasoning_content`, tool-call deltas, finish_reason, usage
- temperature, top_p, top_k, max_tokens, stop, seed, penalties
- `response_format` (text/json_schema)
- `reasoning_effort`, chat-template kwargs
- OpenAI-style errors, request IDs, cancellation, timeouts

### Tool calling

- Render tool schemas with the Qwen4 chat template.
- Parse Qwen4 tool-call format; validate JSON schema.
- Support multiple/parallel calls; stream partial arguments.
- Tool result messages and multi-turn loops.
- Retry/repair for invalid JSON.
- Optional constrained decoding/GBNF if parse rate <95%.

### Backend

- `Engine` interface: mock, single-device bmodel, PP bmodel.
- Request queue, KV slots, prefix cache, PP pipeline controller.
- Single-request serialization first; 2 slots at 256K; 1 slot at 512K.
- Metrics: TTFT, tok/s, queue depth, KV usage, stage timings, thermal.

### Contract tests

- `openai` Python client + pytest
- streaming parser tests
- tool-call suite
- load test, cancellation, error schema

---

## 12. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Per-die vs unified bandwidth | 2–3× decode/prefill difference | Measure in 0.1; choose PP vs TP layout |
| QSA dynamic top-k/gather too slow | 256K/512K prefill minutes | Spike 2.6a/b; block-sharing; host indexer; fixed block pattern |
| N-gram table memory | 512K/1M OOM | Host-BF16 gather; shard by heads |
| Reference model on 16 GB | No clean BF16 KLD | Small golden set with offload or cloud |
| MoE executed densely | Decode collapses to 2–3 tok/s | Verify expert sparsity; kernel tuning |
| int4 accuracy | KLD gate fails | Mixed W4/W8; per-layer sensitivity |
| 75 W passive thermals | 10–20% sustained loss | Airflow; monitor; throttle tests |
| No vendor support | Blocked on SC7-specific runtime | Public `cv84x6`/`bm1684x` targets; PP fallback |
| Tokenizer mismatch | Wrong outputs, tool calls | Parity harness before model work |

---

## 13. Decisions / open questions

1. Team size and roles: compiler/runtime vs serving vs eval.
2. Is 512K the release target, or is 256K enough with 512K preview?
3. Text-only first, or vision required?
4. Reference policy: slow local BF16 golden vs rented 80–141 GB GPU for one-time golden set.
5. Card topology: unified 48 GB vs 3 × 16 GB; per-die vs aggregate bandwidth.
6. If the card requires a non-public SC7 runtime, do we fall back to CV84X6/BM1684X public targets or stop?

---

## 14. First 10 working days

1. Attach card; run topology/microbenchmarks: `lspci`, `bm-smi`, `/proc/sgdrv`, memory bandwidth, matmul/attention.
2. Run Qwen3.6-35B-A3B baseline; record 8K/32K TTFT and tok/s.
3. Spike Qwen4 reference on RTX 5080: vLLM 4-bit + CPU offload, and BF16 CPU-offload for a tiny golden set.
4. Freeze toolchain commits; build reproducible container.
5. Build mock OpenAI server + contract tests + tokenizer/chat-template parity harness.

---

## 15. Public references

- `sophgo/TPU-MLIR` master — Qwen3.5 converter, `qwen3_5_moe`, PP, quant recipes.
- `sophgo/LLM-TPU` main — Qwen3.5/3.6 demos, `cpp_demo_pp`, prebuilt bmodels.
- `huggingface.co/ukisai/Swift-Qwen4-35B-A3B` — config, chat template, tokenizer, BF16 weights.
- `huggingface.co/Qwen/Qwen4-35B-A3B` — base config/model card.
- `huggingface.co/Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound` — Qwen3.6 bootstrap/quant reference.
- Sophgo public product pages: SC7 HP75-2, SC7 FP150, CV84X6.
- Sophgo public model server (`dfss`) — prebuilt Qwen3.6/Qwen3.5 bmodels.

---

## 16. Not in scope (for now)

- Training or fine-tuning.
- Vision/video input.
- 1M as a release blocker.
- TP=3.
- Vendor-private branches/SDKs.
- Multi-tenant production security beyond API keys/rate limits.

---

## 17. Software stack and proprietary dependencies

### Dependency inventory

| Layer | Component | License / availability | Needed for | Risk |
|---|---|---|---|---|
| Driver | Sophgo PCIe driver + firmware | Proprietary binary; distributed with `libsophon` packages | Card operation | Public version may not cover SC7/CV84X6; no vendor support |
| Runtime | `libsophon`, `bmlib`, `bmrt` (`tpu-runtime`) | **Apache-2.0**, source in `sophgo/libsophon` | bmodel load/execute, memory, multi-device | Public packages may lag hardware |
| Compiler | TPU-MLIR frontend/MLIR | **BSD-2-Clause** except third-party | Qwen4 lowering, quantization, bmodel generation | No Qwen4 converter; we implement it |
| Compiler backend | `nntoolchain` `libbackend_*.so`, `libcmodel_*.so`, kernel modules | **Prebuilt, source not public**; license unclear | Codegen, cmodel, op lowering | Black box; op coverage for QSA/TopK/Gather/MoE |
| bmodel format/tools | `tpu-bmodel`, `model_tool`, `llm_combine` | Open (libsophon / TPU-MLIR) | bmodel combine/inspect | Mostly fine |
| TPU v7 runtime | `libtpuv7_rt.so`, `libtpuv7_modelrt.so`, emulator | **Prebuilt, no public source** | Only if SC7 requires the `tpuv7` path | Hard blocker if public path is not CV84X6/BM1684X |
| Custom ops | `customlayer`, `tpu-cpuop` | Open | Escape hatch for unsupported ops | CPU/host fallback is slow |
| Reference | CUDA/cuDNN/NVIDIA driver | Proprietary | RTX 5080 reference only | Not shipped; reference only |
| Reference | PyTorch, vLLM, transformers, tiktoken | Open (BSD/Apache/MIT) | Reference server, KLD | Fine |
| Serving | FastAPI, uvicorn, Pydantic, Jinja2, jsonschema, sse-starlette | Open | OpenAI/Anthropic API, tools, streaming | Fine |
| Base code | DwarfStar / ds4 | **MIT** | **Serving base**: OpenAI/Responses/Anthropic server, agent, tools, KV store | Selected; keep C server, replace engine |
| Reference code | Strata | **MIT** | Qwen4 QSA/PLE/HC/MTP algorithms, 3×16 GB memory proof, eval ideas | Reference only; engine not reusable directly |

**Key point:** the runtime (`libsophon`/`bmrt`) is open source, but the **compiler backend and firmware are proprietary**. We can debug and patch the runtime; we cannot fix codegen bugs without vendor help. The escape hatch is custom CPU ops or re-expressing the graph.

### What “no vendor support” means

- We can build from public `sophgo/libsophon`, `sophgo/tpu-mlir`, `sophgo/LLM-TPU`.
- We cannot get a Qwen4 converter, QSA kernel, SC7 firmware fix, or private `nntoolchain` update.
- If the card only works with a non-public SC7 runtime, the project is blocked at hardware bring-up. The fallback is to use public `cv84x6` / `bm1684x` targets, assuming the card is compatible.

---

## 18. Stack decision — settled on ds4 B lane

### Decision

Use **ds4 as the serving base** and implement the TPU compute behind its existing `ds4_engine` / `ds4_session` C API.

```
┌─────────────────────────────────────────────────────────────┐
│ ds4-server / ds4-agent / ds4-cli  (C, MIT)                  │
│  OpenAI Chat, Responses, Anthropic Messages, SSE            │
│  tools, reasoning, sessions, Qwen4 chat/tool rendering      │
│  ds4-kvstore prefix cache                                   │
└───────────────────────────┬─────────────────────────────────┘
                            │  ds4.h (C ABI)
┌───────────────────────────▼─────────────────────────────────┐
│ ds4.c host engine (C, MIT)                                  │
│  public ds4_engine_open / ds4_session_sync / eval / sample  │
│  Qwen4 tokenizer, chat/tool rendering, sampling, checkpoint │
│  DS4_BACKEND_TPU dispatch; public ABI unchanged             │
└───────────────────────────┬─────────────────────────────────┘
                            │  tpu/engine.h (internal C ABI)
┌───────────────────────────▼─────────────────────────────────┐
│ TPU execution module (C skeleton + vendored libsophon; executor next) │
│  bmodel load, device init, KV/state, prefill/decode         │
│  logits staging, payload body, future PP stages             │
│  libbmrt / libbmlib (C API)                                 │
└───────────────────────────┬─────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────┐
│ Sophgo runtime + driver + bmodel                            │
│  libsophon (Apache-2.0) + proprietary firmware/backend      │
└─────────────────────────────────────────────────────────────┘
```

### Components

- **Server/agent: ds4, unchanged initially.** MIT C code. We get OpenAI Chat, OpenAI Responses, Anthropic Messages, SSE, tool calls, reasoning separation, multi-session, Qwen4 chat/tool syntax, and a working agent. This is the single biggest time saver.
- **Engine module: additive code behind `ds4.h`, not a replacement adapter.** The public `ds4_engine`/`ds4_session` objects and their C ABI stay in `ds4.c`. A `DS4_BACKEND_TPU` branch dispatches execution to `tpu/engine.{h,c}`, which owns bmodel load, device init, KV layout, PP=3 stages (later), sampling/logits staging, cancellation/progress, and KV payload I/O. The bmrt/libbmlib calls are confined to `tpu/bmodel.{h,c}`; a tiny `tpu/bmodel_guard.cpp` converts libbmrt’s C++ exceptions into C errors. The pre-hardware skeleton vendors libsophon, parses/loads a real bmodel, and probes the device; real execution is the next step.
- **Tokenizer/chat: keep ds4’s Qwen4 tokenizer and rendering.** ds4 already tokenizes Qwen4 chat/tool text and has golden tests. We must feed it the Qwen4 tokenizer/vocab from our model directory; do not replace it with a second tokenizer path.
- **Compiler: Python TPU-MLIR + new Qwen4 converter.** Offline only. The serving stack remains C/C++.
- **Evaluation: Python + ds4 reference.** KLD/tool/perf harness is offline; use ds4 on CPU/CUDA as the behavior oracle.
- **Strata: reference only.** Use it for Qwen4 QSA/PLE/HC/MTP algorithms, 3×16 GB memory layout, and eval ideas. Do not fork its engine.

### Why ds4, not a new Python API

| Criterion | ds4 B lane | New C++ core + Python FastAPI |
|---|---|---|
| OpenAI/Responses/Anthropic | Already implemented | Rebuild or vendor |
| Tool calling + Qwen4 syntax | Already implemented and tested | Rebuild + parity work |
| SSE, reasoning, sessions | Already implemented | Rebuild |
| Agent loop | Already implemented | Rebuild |
| KV prefix cache | Server logic exists | Rebuild |
| Language | C server + C++ adapter | C++ core + Python |
| Coupling risk | High: ds4 engine API/tokenizer | Low: clean boundary |
| Effort | ~12–16 pw adapter + server work | ~14–22 pw server/core work |

ds4 wins on “complete serving surface per unit effort.” The cost is coupling to ds4’s engine API, tokenizer, and model-family branches.

### Repository layout

The workspace root **is** the `nekromant/ds4-sophgo` fork working tree. The
fork tracks `antirez/ds4`; branch `antirez-main` mirrors the pinned upstream
base, and all project work happens on `sophgo-tpu`.

```
# workspace root = fork of antirez/ds4 (MIT)
ds4.c, ds4.h, ds4_server.c, ds4_agent.c, ds4_kvstore.c ...
tpu/
  engine.c/.h                # engine/session policy and inspect summary
  bmodel.c/.h                # the only libbmrt/libbmlib caller; runtime C ABI
  bmodel_guard.cpp           # exception boundary around bmrt_get_bmodel_info
  vendor/libsophon/          # pinned public headers + reference libbmrt/libbmlib
  kv.cpp/.h                  # future: KV layout, int8/k8v4, payload save/load
  pp.cpp/.h                  # future: pipeline stages, device handoff
  ngram.cpp/.h               # future: host/SSD n-gram gather
  tokenizer_bridge.cpp       # future: optional bridge if ds4 tokenizer needs help
compiler/                    # Qwen4 converter patches for tpu-mlir
eval/                        # KLD, tool suite, needle, perf (Python)
third_party/                 # vendored Strata algorithm notes, not engine
reference/                   # gitignored local-only material
  LLM-TPU/                   # Sophgo LLM-TPU demo tree
  onnx/                      # ONNX export venv + cache
  sophon-demo/               # Sophgo sophon-demo tree
```

Pinned upstream base: `859d5381b8071de3f6f1fb922bc196d2ab804a39`
(`antirez/ds4` `main`). `sophgo-tpu` starts from this commit so later rebases
against upstream are deliberate and reproducible.

### Rejected alternatives

| Option | Verdict |
|---|---|
| New C++ core + Python FastAPI as primary | Viable, but reimplements a server ds4 already provides. Keep only as fallback. |
| Fork Strata engine | No; GPU kernel engine vs bmodel whole-graph runtime. |
| Fork ds4 engine and add TPU kernels | No; 492 `ds4_gpu_*` kernel functions, wrong abstraction. |
| Fork ds4 server + bmodel engine (B lane) | **Yes — selected.** |
| Vendor SDK | Unavailable by project constraint. |

---

## 19. Strata / DwarfStar reuse plan

### Why Strata is highly relevant

Strata is MIT-licensed and already demonstrates **Qwen4-35B-A3B on 3 × V100-PCIE-16GB (48 GiB total)**:

- `docs/QWEN4_35B.md`: 3×16 GB, layer split 12/14/14, `--kv fp16` / int8, 1M context, PLE table on SSD, MTP.
- `docs/QSAROWS.md`: QSA decode kernels, top-k policy, indexer details.
- `engine/include/strata/kernels/native_qsa*.hpp`, `qsa_topk_policy.hpp`, `qsa_decode_attn.hpp`.
- `engine/include/strata/ngram/ple_reader.hpp`: n-gram table read from SSD, `issue`/`collect` prefetch, row cache.
- `engine/include/strata/core/ple_residency.hpp`, `prefill/ple_batch_cap.hpp`.
- `engine/include/strata/kernels/hc_soa128_contract.hpp`, Qwen4 HC kernels/tests.
- `terminal/serve/server_parts/openai_api.py`, `anthropic_api.py`, `structured.py`, `mcp.py`.
- `engine/tests/qwen4/q4_drift.py`, `q4_exact.py`, `q4_prompts.py`, `kv/` tests.

This is the closest public analogue to our target: 3 × 16 GB, Qwen4, QSA, PLE, MTP, OpenAI API. It does **not** run on TPU, but it validates the memory strategy and gives us algorithms/tests.

### What to borrow

| Area | Borrow | How |
|---|---|---|
| OpenAI/Anthropic API | `terminal/serve/server_parts/*`, `structured.py`, `mcp.py` | Vendor/fork MIT code; replace Strata engine client with our C++/bmodel worker |
| Qwen4 tokenizer/chat/tool format | `terminal/tests/data/qwen4/`, dialects, golden tests | Port to our Python layer; use as parity oracle |
| KLD/drift harness | `engine/tests/qwen4/q4_drift.py`, `q4_exact.py`, `kv/` | Adapt metrics/datasets; compare against HF reference |
| PLE on-disk/host | `ngram/ple_reader.hpp`, `ple_residency`, `ple_batch_cap` | Adopt `issue`/`collect` prefetch + row cache design for host/SSD table |
| QSA algorithms | `qsa_topk_policy`, `native_qsa_*`, `QSAROWS.md` | Use as algorithm reference; implement TPU/custom lowering separately |
| HC / MTP | HC kernels/tests, MTP docs/tools | Use parity vectors and acceptance metrics; implement TPU path separately |
| 3×16 GB layout | `docs/QWEN4_35B.md` | Adopt layer split, PLE on host/SSD, int8/k8v4 KV, MTP placement |

### What not to do

- **Do not fork the Strata engine as the target runtime.** It is a kernel-level GPU engine; bmodel is a compiled graph. The integration cost is larger than building a thin C++ core around `libbmrt`.
- **Do not fork DwarfStar as the target runtime.** It is compact and MIT, but Metal/CUDA/ROCm. Use it as a Qwen4 C reference and agent/tool behavior oracle.
- **Do not copy CUDA kernels into the TPU path.** Use them for math/parity, not execution.

### DwarfStar / ds4 — explicit assessment

DwarfStar (`antirez/ds4`) is **MIT**, self-contained C, and explicitly supports **Qwen4-35B-A3B**:

- `docs/QWEN4_35B.md`: 40 trunk layers + 1 MTP layer, 256 experts top-8, BF16 n-gram table **38.15 GiB**, routed experts Q4_K, vision encoder included.
- Two public GGUF builds: Q4_K routed (61.70 GiB including n-gram table; **23.56 GiB excluding** it) and BF16 (105.91 GiB).
- Default: read only requested n-gram rows from GGUF; `--ngrams-in-ram` loads the full table into host RAM.
- `ds4_server.c` / `ds4_agent.c`: OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, SSE streaming, tools, reasoning, multiple sessions, image input.
- `ds4.h`: narrow `ds4_engine` / `ds4_session` boundary with KV state, logits, progress/cancel callbacks — a good API design reference.
- CPU backend (`make cpu`, `-DDS4_NO_GPU`) compiles the CPU reference kernels; useful for slow reference runs on the 128 GB host.
- CUDA/ROCm/Metal backends for the RTX 5080 reference; SSD streaming for models larger than VRAM.
- Qwen4 quant recipe: Q4_K routed experts, BF16 everything else, BF16 n-gram table on disk. This is directly relevant to our int4 recipe.
- `ds4_eval.c`, `ds4_eval_cases.c`, `ds4_bench.c`, `QA_BEFORE_RELEASES.md`: eval/bench harness.

Measured Qwen4-35B-A3B performance from `docs/QWEN4_35B.md`:

| Machine | Prefill 2K | Prefill 16K | Decode | With `--mtp` |
|---|---:|---:|---:|---:|
| M5 Max (614 GB/s) | 1,906 tok/s | 1,780 tok/s | 69.2 tok/s | 79.3 tok/s (+14.6%) |
| DGX Spark (273 GB/s) | 2,330 tok/s | 2,233 tok/s | 35.7 tok/s | 40.5 tok/s (+13.4%) |

This is a useful bandwidth calibration: at ~273 GB/s, decode is ~36 tok/s; at ~153 GB/s, roughly 20 tok/s if the working set fits. Our card cannot keep all experts resident in 48 GB, so PP/streaming brings it back to the 6–10 tok/s range.

**What to borrow from ds4:**

| Area | Use |
|---|---|
| Qwen4 math/reference | `ds4.c` CPU reference, `ds4_qwen4_*`, `ds4_qwen4_index.cuh`, `ds4_engram.c` |
| Tokenizer/chat/tool formatting | Qwen4 GGUF/tokenizer handling, `ds4_tool_text.h`, prompt-prefix code |
| OpenAI/Responses/Anthropic server | `ds4_server.c` as a behavior oracle; maybe fork if a C-only stack is chosen |
| Agent/tool QA | `ds4_agent.c`, `docs/QWEN4_AGENT_QA.md` fixtures and failure modes |
| Quantization recipe | Q4_K routed + BF16 rest + BF16 n-gram table |
| PLE/ngram offload | `ds4_engram.c`, row decoder, disk/row cache design |
| SSD/expert streaming | `ds4_ssd.c`, `ds4_ssd.h` |
| Eval/bench | `ds4_eval.c`, `ds4_eval_cases.c`, `ds4_bench.c` |

**Settled verdict:** ds4 is the **serving base** (B lane). We fork `ds4_server.c` / `ds4_agent.c` / `ds4_kvstore.c` and keep the existing `ds4_engine`/`ds4_session` objects; a `DS4_BACKEND_TPU` branch dispatches execution to an internal `tpu/` module. We do **not** fork ds4’s engine and add TPU kernels. We still use ds4 as the reference implementation and behavior oracle on CPU/CUDA, and Strata as the Qwen4 algorithm/memory reference.

### Fork strategy: engine backend vs internal TPU module

These are two very different projects:

| Fork | What it means | Difficulty |
|---|---|---|
| **Fork ds4 engine, add TPU compute backend** | Implement the `ds4_gpu_*` kernel API for TPU | **Very hard** |
| **Add an internal `tpu/` execution module behind `ds4.h`** | Keep the C server/tools/API and host session shell; delegate execution | **Chosen** |

Why the engine backend is hard:

- `ds4.c` references **492 distinct `ds4_gpu_*` functions** (attention, MoE, QSA, PLE, KV, sampling, vision, TP).
- Those are **kernel-level** APIs. bmodel is a **whole-graph compiled executor**, not a kernel library. Mapping 492 ops to bmodel launches is the wrong abstraction and would add huge launch overhead.
- ds4 is deliberately model-specific: DeepSeek/GLM/Qwen4 shapes and GGUF Q4_K/Q2_K/MXFP4 layouts are baked into the engine. It is not a generic graph runner.
- QSA, PLE/n-gram, hyper-connections, MTP, vision, KV rewrites, SSD streaming, multi-GPU TP are intertwined with device tensors and backend memory/streams.
- A TPU path would be a fourth backend with a different execution model (whole bmodel, device memory, no CUDA/Metal streams).

Why the server adapter is plausible:

- `ds4_server.c` already provides OpenAI Chat, OpenAI Responses, Anthropic Messages, SSE, tools, reasoning, multi-session, and image input.
- It renders Qwen4 chat/tools itself (`SERVER_MODEL_SYNTAX_QWEN`) and calls `ds4_tokenize_rendered_chat`; the Qwen4 tool syntax and golden tests are there.
- If we implement the text-only subset of `ds4_engine`/`ds4_session` over bmodel, we inherit the complete server/agent layer.
- Text-only subset is roughly 30–40 engine/session functions; vision, MTP, TP, snapshots, imatrix, and distributed can be stubbed initially.
- Costs: C/C++ work, tokenizer/chat parity, KV/prefix-cache semantics, and maintaining a fork of a fast-moving model-specific server.

**Spike (2 pw):** build a mock `ds4_engine`/`ds4_session` that returns deterministic logits, link it to `ds4-server`, and run a 50-case OpenAI tool-call/SSE suite. In parallel, do the same with Strata’s Python `server_parts`. Choose the server layer by measured pass rate and adaptation effort. The bmodel core work is common to both.

### Revised MTP estimate (Strata + ds4)

Both public Qwen4 implementations now agree that MTP is a modest win:

- Strata: +6–15% chat decode, +27% on agent turns.
- ds4: +13–15% on Qwen4 decode (M5 Max and DGX Spark).

Revise the MTP estimate to **~1.1–1.3× central, up to ~1.4× on agentic turns**. Do not plan for 1.5–1.8×.

### Measured data from Strata that changes our estimates

1. **MTP is smaller than we thought.** Strata’s Qwen4 measurements on V100:
   - 2× V100: chat decode +15%, agent turn +27%.
   - 1× V100: chat decode +6%, agent turn +27%.
   - Revise our MTP estimate from 1.5–1.8× to **~1.1–1.3× central, up to ~1.4×** on agentic turns. MTP is still worth doing, but it is not a 2× win.

2. **1M context memory is more feasible than the BF16 math suggests.** Strata reports ~3.09 GiB pinned KV for a full 1M context with int8/k8v4 KV, PLE table on SSD. Our 20 GB BF16 KV estimate is the conservative case. With KV quantization, 1M memory may fit; **prefill time on the TPU remains the blocker**, not RAM.

3. **3×16 GB is enough for Qwen4** with PLE on SSD/host and expert streaming. Strata’s 3×V100 run validates the capacity plan. Our card’s problem is bandwidth/compute (153 GB/s vs ~2.7 TB/s HBM), not capacity.

4. **Sanity check on speed:** Strata gets ~100 tok/s decode on 3×V100. Our card has roughly 1/18th the memory bandwidth, implying ~5–6 tok/s — consistent with our PP=3 estimate of 6–10 tok/s. Prefill ~2.5k tok/s on V100 vs ~1k tok/s expected on the card is also consistent.

---

## 20. SSD streaming / KV offload in the B lane

Important distinction: **ds4 “SSD streaming” is routed-expert weight streaming, not KV paging.** The n-gram table is a separate on-disk path. KV is kept in RAM/VRAM; `ds4_kvstore` is a disk **checkpoint/prefix cache**, not live KV paging.

| Feature | Where it lives in ds4 | Automatic in B lane? | Reality |
|---|---|---|---|
| OpenAI/Responses/Anthropic/tools/SSE/agent | `ds4_server.c`, `ds4_agent.c` | **Yes** | Reuse directly |
| Qwen4 chat/tool rendering | `ds4_server.c` + `ds4.c` tokenizer | Mostly | Need tokenizer/chat parity |
| KV checkpoint / prefix cache on SSD | `ds4_kvstore` + `ds4_session_save_payload`/`load_payload` | **Yes, if engine hooks implemented** | Server logic reusable; engine must serialize/restore KV |
| Live KV paging to SSD | Not a ds4 feature | **No** | New engine feature; likely unnecessary and slow |
| Routed-expert SSD streaming | `ds4_ssd.c` + GGUF expert reader + backend | **No** | Engine/backend feature; must be rebuilt for bmodel |
| Qwen3.8-Flash-Next | ds4 `qwen4exp` graph + SSD streaming | **No** | New converter + expert paging; separate project |

### 35B: do not depend on streaming

Qwen4-35B-A3B fits in 48 GB with all experts resident:

- Q4_K routed weights: **23.56 GiB** excluding the n-gram table.
- N-gram table: **38.15 GiB BF16**, host/SSD.
- KV at 512K: ~10 GB BF16, less with int8/k8v4.

So the first Qwen4 engine should be **fully resident**. No expert streaming, no KV paging. This keeps the first milestone simple.

### Making expert streaming work on TPU

Public `libbmrt` loads bmodel weights resident, but it does expose weight-update primitives:

- `bmrt_update_bmodel_weight_with_decrypt`
- `bmrt_empty_bmodel_weight_with_decrypt`
- internal `update_bmodel_coeff` / `BmCoeff::Update` (currently “for LoRA update”)

These copy coefficient data into already-allocated device memory by `net_idx` / `mem_idx` / `weight_idx`. They are not a demand-paging API, but they could be the primitive for an expert cache **if** TPU-MLIR emits routed experts as separate coefficient blocks with stable indices.

That means expert streaming is a **compiler + runtime project**, not a server flag:

1. TPU-MLIR: emit per-expert (or per-expert-group) coeff blocks and expose their indices.
2. Engine: host-RAM expert cache + LRU + prefetch; call `bmrt_update_bmodel_weight` / `update_bmodel_coeff` to page selected experts.
3. Backend: SSD cold tier → host RAM → PCIe → device. There is no GPUDirect Storage; SSD reads are host-mediated.
4. Validate with Qwen4 first (even though it fits), then Qwen3.8.

Alternative: per-expert bmodels with host-side routing (DeepSeek-V2 LLM-TPU style). More launch overhead, but uses only existing runtime APIs.

**Priority:** host-RAM expert cache first, SSD as cold tier second. PCIe latency/bandwidth will dominate; SSD-only paging will be slow.

### Qwen3.8-Flash-Next reality check

From ds4 `docs/QWEN38_FLASH_NEXT.md`:

| Build | File size | Resident weights | N-gram table |
|---|---:|---:|---:|
| Q2 | 137.10 GiB | **41.73 GiB** | 95.37 GiB on disk |
| Q4 | 165.11 GiB | **69.74 GiB** | 95.37 GiB on disk |

- Q2 resident weights + KV/workspace may fit 48 GB only at short context; Q4 does not.
- Qwen3.8 uses `qwen4exp` (gated delta-net, block-sparse attention, hyper-connections, n-gram, MoE, MTP), so the Qwen4 converter is a starting point, not the whole job.
- The 95 GiB n-gram table needs row-cache/SSD handling; a BF16 table will not fit host RAM alongside weights.
- Expert streaming is mandatory for Q4/long context; this is a second major project after Qwen4.

**Hybrid option:** keep ds4’s GPU/CPU engine for Qwen3.8 (with native SSD streaming) and use the bmodel engine for Qwen4 on TPU. The server can route by model family. This opens the Qwen3.8 lane without requiring TPU expert paging first.

---

## 21. Immediate stack decisions and next actions

### Decisions

1. **Serving base: ds4 B lane.** Fork `antirez/ds4` server/agent/kvstore (MIT); keep the C server.
2. **Engine: internal TPU execution module behind the existing `ds4.h` ABI** (`tpu/engine.{h,c}` plus the `tpu/bmodel.{h,c}` runtime layer). The public `ds4_engine`/`ds4_session` objects are not replaced. The module owns bmodel, KV, PP, sampling/logits staging, cancellation/progress, and payload body. The pre-hardware tree vendors libsophon and parses/loads a real bmodel; the executor is next.
3. **No Python FastAPI as primary.** Python only for compiler and offline KLD/eval. Keep Python API as fallback only.
4. **First scope: text-only Qwen4, resident experts, 8K → 128K → PP=3 256K/512K.** MTP and vision are off initially.
5. **Compiler:** public TPU-MLIR + new Qwen4 converter; custom CPU ops as escape hatch.
6. **KV store:** reuse ds4 `ds4_kvstore`; implement engine payload save/load for prefix caching.
7. **Expert streaming:** not automatic. 35B stays resident; host-RAM expert cache + bmrt weight-update for larger models later.
8. **Qwen3.8:** hybrid lane first (ds4 GPU/CPU engine) or later TPU expert paging; not part of Qwen4 MVP.
9. **MTP:** defer; expect ~1.1–1.3×, not 1.5–1.8×.
10. **Reference/oracle:** ds4 Q4_K server on CPU/CUDA; BF16 golden for KLD when available.

### Next actions

1. Fork ds4; build CPU and CUDA reference; run Qwen4 Q4_K `ds4-server`; capture tool/chat/golden fixtures.
2. Implement a mock `ds4_engine`/`ds4_session` adapter returning deterministic logits; link to `ds4-server`; run a 50-case OpenAI tool/SSE suite.
3. Extract/reuse ds4’s Qwen4 tokenizer/chat/tool rendering; define the bmodel engine config contract.
4. Implement the text-only bmodel adapter: open/close, session sync/eval/sample, logits, KV reset, cancellation.
5. Wire an 8K Qwen4 bmodel; then 128K; then PP=3 256K/512K.
6. Implement `ds4_session_save_payload`/`load_payload` and measure prefix-cache hits.
7. Build KLD harness: bmodel vs ds4 Q4_K; add BF16 golden when the reference run is available.
8. License review: `nntoolchain`, `libtpuv7`, ds4 MIT/llama.cpp vendored kernels.

---

## 22. Settled B-lane execution plan

This is the chosen plan. Sections 8–9 (compiler phases) still apply; the B lane replaces the serving/API work and adds internal TPU-module work behind the existing `ds4.h` boundary.

### 22.1 B-lane work packages

| ID | Work | Done when | Effort |
|---|---|---|---:|
| **B0** | ds4 reference baseline | ds4 builds on CPU and CUDA; Qwen4 Q4_K `ds4-server` runs; chat/tool/SSE fixtures captured | 2 pw |
| **B1** | Pre-hardware runtime + bmodel parse | Vendored `libbmrt`/`libbmlib` link into `ds4`/`ds4-server`; `--tpu --bmodel` parses and probes the device; `--inspect --tpu --bmodel` reports runtime/device/memory; invalid and no-device paths fail cleanly; the deterministic stub is removed | 2 pw |
| **B2** | Tokenizer/chat/tool parity | ds4 Qwen4 tokenizer and rendered chat/tool text match HF 100%; stop/tool tokens correct | 3 pw |
| **B3** | bmodel engine core v0 | `ds4_engine_open`, `ds4_session_create/sync/eval/sample/logits`, cancellation/progress; single-device text-only bmodel works | 6 pw |
| **B4** | KV layout + payload I/O | KV reset, position tracking, `ds4_session_save_payload`/`load_payload`; ds4-kvstore prefix cache hits | 3 pw |
| **B5** | Qwen4 8K integration | Qwen4 bmodel runs through `ds4-server`; tools/SSE/reasoning work; KLD gate G2 | 4 pw |
| **B6** | 128K + prefix cache | 128K context, chunked prefill, kvstore reuse; G3 | 3 pw |
| **B7** | PP=3 256K/512K | 3-device pipeline, host n-gram, KV distribution; API/tools at 256K/512K; G4/G5 | 8 pw |
| **B8** | Sessions/concurrency/robustness | 1–2 sessions at 256K; cancellation, timeouts, errors, metrics; load test | 3 pw |
| **B9** | MTP/vision (optional) | MTP draft path and/or vision encode; KLD/tool regression | 4–6 pw |
| **B10** | Expert paging / Qwen3.8 (stretch) | Host-RAM expert cache + bmrt weight update; Qwen3.8 Q2/Q4 support or hybrid lane | 8–12 pw |

**B-lane serving/module total:** ~34–40 pw, on top of the compiler work (~30–40 pw). Overall to 512K remains ~75–85 pw with 3 engineers.

**Reference note:** the local public reference snapshot does not contain LLM-TPU’s `cpp_demo_pp` pipeline-parallel demo. PP=3 is therefore a later validation item (B7), not a pre-hardware blocker; the internal ABI leaves room for stage-aware launch and handoff without changing `ds4.h`.

**B-lane status:** B1 retired the deterministic stub. The current tree vendors the public libsophon runtime, parses and loads a real bmodel, probes the device, and reports an honest no-device or execution-not-implemented error. The next step is hardware load/execution, starting with B3.

### 22.2 Interface mapping

| ds4 API | bmodel implementation |
|---|---|
| `ds4_engine_open` | Load model config, bmodel, devices, tokenizer, PP plan |
| `ds4_engine_*` metadata | From config/bmodel: vocab, layers, context, quant bits, model id |
| `ds4_session_create` | Allocate KV state, workspace, stage buffers |
| `ds4_session_sync` | Prefill/chunked prefill; prefix reuse if supported |
| `ds4_session_eval` | One decode step; returns next-token logits |
| `ds4_session_sample/argmax` | Sample from bmodel logits; penalties/top-k/p/min-p |
| `ds4_session_top_logprobs/copy_logits` | Expose logits from bmodel output |
| `ds4_session_save_payload/load_payload` | Serialize/restore KV + position state for ds4-kvstore |
| `ds4_tokenize_text/rendered_chat` | Reuse ds4 Qwen4 tokenizer/vocab |
| `ds4_token_text/stop tokens` | From tokenizer; Qwen4 reasoning/tool tokens |
| `ds4_session_set_progress/cancel` | Map to bmodel prefill/decode progress and cancellation |
| MTP/vision | Stub first; implement in B9 |

### 22.3 Milestones

| Milestone | Exit |
|---|---|
| **B-M0** | ds4 reference server runs Qwen4 Q4_K; fixtures/KLD baseline captured |
| **B-M1** | Mock adapter + ds4-server passes API/tool/SSE contract suite |
| **B-M2** | Qwen4 8K bmodel through ds4-server; tools/reasoning/streaming; KLD G2 |
| **B-M3** | 128K; prefix cache; G3 |
| **B-M4** | PP=3 256K/512K; API/tools; G4/G5 |
| **B-M5** | MTP/vision optional |
| **B-M6** | Qwen3.8 hybrid lane or TPU expert paging (stretch) |

### 22.4 B-lane MVP definition

The first useful release is:

- `ds4-server` on the SC7 card
- Qwen4-35B-A3B, text-only, int4, resident experts
- 8K context first, then 128K
- OpenAI Chat Completions + SSE + tools + reasoning separation
- ds4 Qwen4 chat/tool rendering
- KV reset and basic prefix cache
- KLD G2 and 50-case tool-call suite passing
- No vision, no MTP, no expert streaming, no Qwen3.8

That is the shortest path to “real API server with tool calling.” Long context, PP=3, MTP, and streaming come after.

### 22.5 Decision log

| Date | Decision | Rationale |
|---|---|---|
| 2026-12-27 | Use ds4 B lane as serving base | Complete OpenAI/Responses/Anthropic/tools/agent surface; MIT; Qwen4 support |
| 2026-12-27 | Keep the public `ds4.h` ABI; add an internal `tpu/` execution module | Least intrusive: tokenizer/chat/checkpoint/payload stay in `ds4.c`; session structs stay private |
| 2026-12-27 | Retire the deterministic stub; vendor libsophon and parse a real bmodel | The final interface is `--tpu --bmodel`; a permanent test-only product mode would make it ambiguous. The pre-hardware tree proves the runtime is compiled, linked, and parses an artifact |
| 2026-12-27 | One C++ exception guard behind `extern "C"` | libbmrt aborts on invalid bmodels; `tpu/bmodel_guard.cpp` converts that into an actionable C error without moving engine code to C++ |
| 2026-12-27 | Distinct TPU payload/model-id namespace; pre-executor payload is zero | B4’s real TPU KV can never collide with Metal/CUDA checkpoints, and the current backend can never be accepted as valid KV |
| 2026-12-27 | No Python FastAPI as primary | Avoid reimplementing ds4’s server; Python only for compiler/eval |
| 2026-12-27 | Strata as reference, not base | Qwen4 QSA/PLE/HC/MTP and 3×16 GB memory proof |
| 2026-12-27 | 35B fully resident; no expert streaming initially | 23.56 GiB Q4_K routed + KV fits 48 GB |
| 2026-12-27 | Expert streaming via host-RAM cache + bmrt weight update | SSD-only paging is too slow; no GPUDirect Storage |
| 2026-12-27 | Qwen3.8 as separate/hybrid lane | Q2 41.73 GiB resident, Q4 69.74 GiB; expert paging required |
| 2026-12-27 | MTP ~1.1–1.3× | ds4 + Strata measurements; not 1.5–1.8× |
