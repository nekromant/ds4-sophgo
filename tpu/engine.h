#ifndef DS4_TPU_ENGINE_H
#define DS4_TPU_ENGINE_H

/* Internal TPU execution module behind the public ds4_engine/ds4_session API.
 *
 * This header is intentionally narrow and C-only.  The host (ds4.c) keeps
 * ownership of the tokenizer, chat/tool rendering, sampling, checkpoint
 * bookkeeping and KV-store framing; this module owns only device execution.
 *
 * This change is the pre-hardware skeleton: it parses a bmodel and probes the
 * device, and can load/enumerate nets when a device is present.  Session
 * execution, logits, and KV payloads are deferred until the bmodel executor
 * lands.  All libbmrt/libbmlib calls live in tpu/bmodel.c behind its own C ABI,
 * so this module stays free of bmrt headers.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ds4_tpu_engine ds4_tpu_engine;
typedef struct ds4_tpu_session ds4_tpu_session;

/* Engine options are provided by the host after it has loaded the Qwen4
 * GGUF metadata and vocabulary.  In normal mode `bmodel_path` is required;
 * inspect mode may omit it to report runtime/device information only. */
typedef struct {
    int n_vocab;          /* host vocabulary size */
    int n_layers;         /* model layer count (metadata only for now) */
    int n_embd;           /* model embedding dimension (metadata only) */
    int ctx_size;         /* requested context size */
    uint32_t prefill_chunk;
    int eos_id;           /* token emitted when a future executor stops */
    int model_id;         /* host-selected TPU model/cache id */
    const char *bmodel_path;  /* bmodel artifact; required unless inspect */
    bool inspect;         /* parse/probe only, report instead of serving */
} ds4_tpu_engine_options;

/* Open/close the TPU execution engine.  Normal mode parses the bmodel, probes
 * the device, loads/enumerates nets when a device exists, and then fails with
 * "execution is not implemented" so the server never starts half-working.
 * Inspect mode succeeds after parsing/probing and is summarized by
 * ds4_tpu_engine_summary(). */
int ds4_tpu_engine_open(ds4_tpu_engine **out,
                        const ds4_tpu_engine_options *opt,
                        char *err, size_t errlen);
void ds4_tpu_engine_close(ds4_tpu_engine *e);

int ds4_tpu_engine_vocab_size(const ds4_tpu_engine *e);
int ds4_tpu_engine_model_id(const ds4_tpu_engine *e);
int ds4_tpu_engine_eos(const ds4_tpu_engine *e);

/* Print runtime version, device count, parsed bmodel memory sizes, and the
 * loaded net list when a device exists.  Inspect mode only. */
void ds4_tpu_engine_summary(const ds4_tpu_engine *e);

/* Per-session lifecycle.  Until the executor lands these fail closed with a
 * clear "TPU execution is not implemented yet" error. */
int ds4_tpu_session_create(ds4_tpu_session **out,
                           ds4_tpu_engine *e,
                           char *err, size_t errlen);
void ds4_tpu_session_free(ds4_tpu_session *s);
void ds4_tpu_session_reset(ds4_tpu_session *s);

/* Sync to a prompt ending at `pos` and leave logits for the first completion
 * token.  Logits are copied into `logits` (n_vocab floats). */
int ds4_tpu_session_sync(ds4_tpu_session *s, int pos,
                         float *logits, int logits_cap,
                         char *err, size_t errlen);

/* Consume one sampled token and leave logits for the next token. */
int ds4_tpu_session_eval(ds4_tpu_session *s, int token,
                         float *logits, int logits_cap,
                         char *err, size_t errlen);

/* Copy the current logits (last sync/eval result) to `out`. */
int ds4_tpu_session_copy_logits(const ds4_tpu_session *s,
                                float *out, int cap);

int ds4_tpu_session_pos(const ds4_tpu_session *s);

/* The pre-execution backend stores no device KV payload. */
uint64_t ds4_tpu_session_payload_bytes(const ds4_tpu_session *s);
int ds4_tpu_session_save_payload(ds4_tpu_session *s, FILE *fp,
                                 char *err, size_t errlen);
int ds4_tpu_session_load_payload(ds4_tpu_session *s, FILE *fp,
                                 uint64_t payload_bytes,
                                 char *err, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif /* DS4_TPU_ENGINE_H */
