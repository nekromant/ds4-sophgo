/* Deterministic TPU stub execution module.
 *
 * No device, runtime, or external model library is touched here.  The module
 * only needs a vocabulary size and a host-tokenized script; it then emits a
 * one-hot logit vector for the next script token, falling back to EOS after
 * the script is exhausted.  This is enough to exercise ds4's OpenAI chat,
 * Responses, Anthropic, SSE, tool-call, sampling and checkpoint paths before
 * the real bmodel executor exists.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200112L
#endif

#include "engine.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DS4_TPU_STUB_CHOSEN_LOGIT 1000.0f

struct ds4_tpu_engine {
    ds4_tpu_engine_options opt;
    char *stub_text;   /* owned copy of opt.stub_text */
    int n_vocab;
    int eos_id;
    int model_id;
    bool stub;
};

struct ds4_tpu_session {
    ds4_tpu_engine *engine;
    int *script;
    int script_len;
    int script_cap;
    int cursor;        /* next script token index */
    int pos;
    bool script_set;
    bool logits_valid;
    float *logits;     /* n_vocab scratch */
};

static void tpu_set_err(char *err, size_t errlen, const char *msg) {
    if (err && errlen) snprintf(err, errlen, "%s", msg);
}

static char *tpu_strdup(const char *s) {
    if (!s) return NULL;
    const size_t n = strlen(s) + 1;
    char *copy = malloc(n);
    if (copy) memcpy(copy, s, n);
    return copy;
}

int ds4_tpu_engine_open(ds4_tpu_engine **out,
                        const ds4_tpu_engine_options *opt,
                        char *err, size_t errlen) {
    if (!out) {
        tpu_set_err(err, errlen, "missing TPU engine output handle");
        return 1;
    }
    *out = NULL;
    if (!opt) {
        tpu_set_err(err, errlen, "missing TPU engine options");
        return 1;
    }
    if (opt->bmodel_path && opt->bmodel_path[0]) {
        tpu_set_err(err, errlen,
                    "TPU bmodel execution is not implemented; "
                    "use --tpu-stub without --bmodel for the deterministic stub");
        return 1;
    }
    if (!opt->stub) {
        tpu_set_err(err, errlen,
                    "TPU backend requires --tpu-stub until a bmodel executor is available");
        return 1;
    }
    if (opt->stub_delay_ms < 0) {
        tpu_set_err(err, errlen, "TPU stub delay must not be negative");
        return 1;
    }
    if (opt->n_vocab <= 0) {
        tpu_set_err(err, errlen, "TPU engine requires a positive vocabulary size");
        return 1;
    }
    if (opt->eos_id < 0 || opt->eos_id >= opt->n_vocab) {
        tpu_set_err(err, errlen, "TPU engine EOS token is outside the vocabulary");
        return 1;
    }

    ds4_tpu_engine *e = calloc(1, sizeof(*e));
    if (!e) {
        tpu_set_err(err, errlen, "out of memory opening TPU engine");
        return 1;
    }
    e->opt = *opt;
    e->n_vocab = opt->n_vocab;
    e->eos_id = opt->eos_id;
    e->model_id = opt->model_id;
    e->stub = true;
    const char *text = (opt->stub_text && opt->stub_text[0]) ?
        opt->stub_text : DS4_TPU_DEFAULT_STUB_TEXT;
    e->stub_text = tpu_strdup(text);
    e->opt.stub_text = NULL;  /* not owned by the caller */
    if (!e->stub_text) {
        free(e);
        tpu_set_err(err, errlen, "out of memory copying TPU stub text");
        return 1;
    }
    *out = e;
    return 0;
}

void ds4_tpu_engine_close(ds4_tpu_engine *e) {
    if (!e) return;
    free(e->stub_text);
    free(e);
}

int ds4_tpu_engine_vocab_size(const ds4_tpu_engine *e) {
    return e ? e->n_vocab : 0;
}

int ds4_tpu_engine_model_id(const ds4_tpu_engine *e) {
    return e ? e->model_id : 0;
}

int ds4_tpu_engine_eos(const ds4_tpu_engine *e) {
    return e ? e->eos_id : -1;
}

bool ds4_tpu_engine_is_stub(const ds4_tpu_engine *e) {
    return e && e->stub;
}

const char *ds4_tpu_engine_stub_text(const ds4_tpu_engine *e) {
    return e ? e->stub_text : NULL;
}

int ds4_tpu_session_create(ds4_tpu_session **out,
                           ds4_tpu_engine *e,
                           char *err, size_t errlen) {
    if (!out || !e) {
        tpu_set_err(err, errlen, "missing TPU session output or engine");
        return 1;
    }
    *out = NULL;
    ds4_tpu_session *s = calloc(1, sizeof(*s));
    if (!s) {
        tpu_set_err(err, errlen, "out of memory creating TPU session");
        return 1;
    }
    s->engine = e;
    s->logits = malloc((size_t)e->n_vocab * sizeof(float));
    if (!s->logits) {
        free(s);
        tpu_set_err(err, errlen, "out of memory allocating TPU logits");
        return 1;
    }
    *out = s;
    return 0;
}

void ds4_tpu_session_free(ds4_tpu_session *s) {
    if (!s) return;
    free(s->script);
    free(s->logits);
    free(s);
}

void ds4_tpu_session_reset(ds4_tpu_session *s) {
    if (!s) return;
    s->cursor = 0;
    s->pos = 0;
    s->logits_valid = false;
}

int ds4_tpu_session_set_script(ds4_tpu_session *s,
                               const int *tokens, int n,
                               char *err, size_t errlen) {
    if (!s) {
        tpu_set_err(err, errlen, "missing TPU session");
        return 1;
    }
    if (n < 0 || (n > 0 && !tokens)) {
        tpu_set_err(err, errlen, "invalid TPU stub script");
        return 1;
    }
    if (n > s->script_cap) {
        int cap = s->script_cap ? s->script_cap : 64;
        while (cap < n) cap *= 2;
        int *grown = realloc(s->script, (size_t)cap * sizeof(int));
        if (!grown) {
            tpu_set_err(err, errlen, "out of memory storing TPU stub script");
            return 1;
        }
        s->script = grown;
        s->script_cap = cap;
    }
    if (n > 0) memcpy(s->script, tokens, (size_t)n * sizeof(int));
    s->script_len = n;
    s->cursor = 0;
    s->script_set = true;
    return 0;
}

static int tpu_fill_logits(ds4_tpu_session *s, int token,
                           float *logits, int logits_cap,
                           char *err, size_t errlen) {
    if (!s || !s->engine) {
        tpu_set_err(err, errlen, "missing TPU session or engine");
        return 1;
    }
    if (!logits || logits_cap < s->engine->n_vocab) {
        tpu_set_err(err, errlen, "TPU logits buffer is too small");
        return 1;
    }
    if (token < 0 || token >= s->engine->n_vocab) {
        tpu_set_err(err, errlen, "TPU logits token is outside the vocabulary");
        return 1;
    }
    memset(s->logits, 0, (size_t)s->engine->n_vocab * sizeof(float));
    s->logits[token] = DS4_TPU_STUB_CHOSEN_LOGIT;
    memcpy(logits, s->logits, (size_t)s->engine->n_vocab * sizeof(float));
    s->logits_valid = true;
    ds4_tpu_stub_delay(s->engine);
    return 0;
}

int ds4_tpu_session_sync(ds4_tpu_session *s, int pos,
                         float *logits, int logits_cap,
                         char *err, size_t errlen) {
    if (!s) {
        tpu_set_err(err, errlen, "missing TPU session");
        return 1;
    }
    if (pos < 0) {
        tpu_set_err(err, errlen, "invalid TPU session position");
        return 1;
    }
    s->pos = pos;
    s->cursor = 0;
    /* The stub always restarts its script at the beginning of a new
     * completion.  If no script was installed, the completion is EOS. */
    const int token = (s->script_set && s->script_len > 0) ?
        s->script[0] : s->engine->eos_id;
    return tpu_fill_logits(s, token, logits, logits_cap, err, errlen);
}

int ds4_tpu_session_eval(ds4_tpu_session *s, int token,
                         float *logits, int logits_cap,
                         char *err, size_t errlen) {
    if (!s) {
        tpu_set_err(err, errlen, "missing TPU session");
        return 1;
    }
    if (!s->logits_valid) {
        tpu_set_err(err, errlen, "TPU session must be synced before eval");
        return 1;
    }
    if (s->pos + 1 >= s->engine->opt.ctx_size && s->engine->opt.ctx_size > 0) {
        tpu_set_err(err, errlen, "TPU context is full");
        return 1;
    }
    (void)token;
    s->cursor++;
    s->pos++;
    const int next = (s->script_set && s->cursor < s->script_len) ?
        s->script[s->cursor] : s->engine->eos_id;
    return tpu_fill_logits(s, next, logits, logits_cap, err, errlen);
}

int ds4_tpu_session_copy_logits(const ds4_tpu_session *s,
                                float *out, int cap) {
    if (!s || !out || !s->logits_valid || !s->engine) return 1;
    if (cap < s->engine->n_vocab) return 1;
    memcpy(out, s->logits, (size_t)s->engine->n_vocab * sizeof(float));
    return 0;
}

int ds4_tpu_session_pos(const ds4_tpu_session *s) {
    return s ? s->pos : 0;
}

uint64_t ds4_tpu_session_payload_bytes(const ds4_tpu_session *s) {
    (void)s;
    return 0;
}

int ds4_tpu_session_save_payload(ds4_tpu_session *s, FILE *fp,
                                 char *err, size_t errlen) {
    (void)s;
    (void)fp;
    tpu_set_err(err, errlen,
                "TPU stub has no serializable KV payload");
    return 1;
}

int ds4_tpu_session_load_payload(ds4_tpu_session *s, FILE *fp,
                                 uint64_t payload_bytes,
                                 char *err, size_t errlen) {
    (void)s;
    (void)fp;
    (void)payload_bytes;
    tpu_set_err(err, errlen,
                "TPU stub has no serializable KV payload");
    return 1;
}

void ds4_tpu_stub_delay(const ds4_tpu_engine *e) {
    if (!e || e->opt.stub_delay_ms <= 0) return;
    struct timespec ts;
    ts.tv_sec = e->opt.stub_delay_ms / 1000;
    ts.tv_nsec = (long)(e->opt.stub_delay_ms % 1000) * 1000000L;
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
        /* keep sleeping the remainder */
    }
}
