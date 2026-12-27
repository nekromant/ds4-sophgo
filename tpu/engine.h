#ifndef DS4_TPU_ENGINE_H
#define DS4_TPU_ENGINE_H

/* Internal TPU execution module behind the public ds4_engine/ds4_session API.
 *
 * This header is intentionally narrow and C-only.  The host (ds4.c) keeps
 * ownership of the tokenizer, chat/tool rendering, sampling, checkpoint
 * bookkeeping and KV-store framing; this module owns only device execution.
 *
 * The current implementation is a deterministic stub: it does not link
 * libbmrt/libsophon, does not load a bmodel, and emits a host-tokenized
 * Lorem ipsum script with one-hot logits.  The same C ABI is the seam the
 * real bmodel executor will fill later.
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

/* Default deterministic completion used when no --tpu-stub-text is given. */
#define DS4_TPU_DEFAULT_STUB_TEXT \
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit."

/* Engine options are provided by the host after it has loaded the Qwen4
 * GGUF metadata and vocabulary.  A bmodel is not required in the stub. */
typedef struct {
    int n_vocab;          /* host vocabulary size */
    int n_layers;         /* model layer count (metadata only in the stub) */
    int n_embd;           /* model embedding dimension (metadata only) */
    int ctx_size;         /* requested context size */
    uint32_t prefill_chunk;
    int eos_id;           /* token emitted after the script is exhausted */
    int model_id;         /* host-selected TPU model/cache id */
    const char *bmodel_path;  /* optional future bmodel artifact */
    bool stub;            /* explicit --tpu-stub selection */
    const char *stub_text;    /* optional --tpu-stub-text override */
    int stub_delay_ms;    /* optional diagnostic delay, stub mode only */
} ds4_tpu_engine_options;

/* Open/close the TPU execution engine.  Fails closed with a clear error when
 * real bmodel execution is requested but not implemented, or when neither
 * stub mode nor a bmodel is selected. */
int ds4_tpu_engine_open(ds4_tpu_engine **out,
                        const ds4_tpu_engine_options *opt,
                        char *err, size_t errlen);
void ds4_tpu_engine_close(ds4_tpu_engine *e);

int ds4_tpu_engine_vocab_size(const ds4_tpu_engine *e);
int ds4_tpu_engine_model_id(const ds4_tpu_engine *e);
int ds4_tpu_engine_eos(const ds4_tpu_engine *e);
bool ds4_tpu_engine_is_stub(const ds4_tpu_engine *e);
const char *ds4_tpu_engine_stub_text(const ds4_tpu_engine *e);

/* Per-session lifecycle. */
int ds4_tpu_session_create(ds4_tpu_session **out,
                           ds4_tpu_engine *e,
                           char *err, size_t errlen);
void ds4_tpu_session_free(ds4_tpu_session *s);
void ds4_tpu_session_reset(ds4_tpu_session *s);

/* Install the host-tokenized script.  Tokens are copied; the caller keeps
 * ownership of the input array.  Resets the script cursor to the start. */
int ds4_tpu_session_set_script(ds4_tpu_session *s,
                               const int *tokens, int n,
                               char *err, size_t errlen);

/* Sync to a prompt ending at `pos` and leave logits for the first completion
 * token (script[0] or EOS).  Logits are copied into `logits` (n_vocab floats). */
int ds4_tpu_session_sync(ds4_tpu_session *s, int pos,
                         float *logits, int logits_cap,
                         char *err, size_t errlen);

/* Consume one sampled token and leave logits for the next script token or EOS. */
int ds4_tpu_session_eval(ds4_tpu_session *s, int token,
                         float *logits, int logits_cap,
                         char *err, size_t errlen);

/* Copy the current logits (last sync/eval result) to `out`. */
int ds4_tpu_session_copy_logits(const ds4_tpu_session *s,
                                float *out, int cap);

int ds4_tpu_session_pos(const ds4_tpu_session *s);

/* The stub stores no device KV payload. */
uint64_t ds4_tpu_session_payload_bytes(const ds4_tpu_session *s);
int ds4_tpu_session_save_payload(ds4_tpu_session *s, FILE *fp,
                                 char *err, size_t errlen);
int ds4_tpu_session_load_payload(ds4_tpu_session *s, FILE *fp,
                                 uint64_t payload_bytes,
                                 char *err, size_t errlen);

/* Diagnostic delay used only when stub_delay_ms is set. */
void ds4_tpu_stub_delay(const ds4_tpu_engine *e);

#ifdef __cplusplus
}
#endif

#endif /* DS4_TPU_ENGINE_H */
