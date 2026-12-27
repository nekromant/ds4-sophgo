/* TPU execution skeleton.
 *
 * This module owns the engine/session lifetime and policy.  It parses a real
 * bmodel and probes the device through tpu/bmodel.c, but never touches libbmrt
 * headers or types directly.  Real prefill/decode, logits, and KV payload I/O
 * are deferred to the hardware follow-up, so session entry points fail closed
 * with a clear diagnostic.
 */

#include "engine.h"

#include "bmodel.h"

#include <stdlib.h>
#include <string.h>

struct ds4_tpu_engine {
    ds4_tpu_engine_options opt;
    char *bmodel_path;      /* owned copy for the summary */
    int n_vocab;
    int eos_id;
    int model_id;
    int device_count;
    bool bmodel_parsed;
    ds4_tpu_bmodel_info bmodel_info;
    ds4_tpu_bmodel_device *device;  /* present only when loaded on hardware */
};

struct ds4_tpu_session {
    ds4_tpu_engine *engine;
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
    if (!opt->inspect && (!opt->bmodel_path || !opt->bmodel_path[0])) {
        tpu_set_err(err, errlen, "TPU backend requires --bmodel FILE");
        return 1;
    }

    ds4_tpu_engine *e = calloc(1, sizeof(*e));
    if (!e) {
        tpu_set_err(err, errlen, "out of memory opening the TPU engine");
        return 1;
    }
    e->opt = *opt;
    e->n_vocab = opt->n_vocab;
    e->eos_id = opt->eos_id;
    e->model_id = opt->model_id;
    if (opt->bmodel_path && opt->bmodel_path[0]) {
        e->bmodel_path = tpu_strdup(opt->bmodel_path);
        if (!e->bmodel_path) {
            ds4_tpu_engine_close(e);
            tpu_set_err(err, errlen, "out of memory copying the bmodel path");
            return 1;
        }
    }

    if (ds4_tpu_bmodel_device_count(&e->device_count, err, errlen) != 0) {
        ds4_tpu_engine_close(e);
        return 1;
    }

    if (e->bmodel_path) {
        if (ds4_tpu_bmodel_parse(e->bmodel_path, &e->bmodel_info,
                                 err, errlen) != 0) {
            ds4_tpu_engine_close(e);
            return 1;
        }
        e->bmodel_parsed = true;
    }

    if (e->device_count > 0 && e->bmodel_parsed) {
        if (ds4_tpu_bmodel_load(&e->device, e->bmodel_path, 0,
                                err, errlen) != 0) {
            ds4_tpu_engine_close(e);
            return 1;
        }
    }

    if (!opt->inspect) {
        if (e->device_count == 0) {
            tpu_set_err(err, errlen,
                        "no Sophgo device found; install the driver and connect a supported device");
        } else if (!e->bmodel_parsed) {
            tpu_set_err(err, errlen, "TPU backend requires --bmodel FILE");
        } else {
            tpu_set_err(err, errlen,
                        "bmodel parsed and loaded, but TPU execution is not implemented yet");
        }
        ds4_tpu_engine_close(e);
        return 1;
    }

    *out = e;
    return 0;
}

void ds4_tpu_engine_close(ds4_tpu_engine *e) {
    if (!e) return;
    ds4_tpu_bmodel_free(e->device);
    free(e->bmodel_path);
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

void ds4_tpu_engine_summary(const ds4_tpu_engine *e) {
    if (!e) return;

    printf("\nTPU runtime: %s\n", ds4_tpu_bmodel_version());
    if (e->device_count == 0) {
        printf("TPU devices: 0 (no Sophgo device)\n");
    } else {
        printf("TPU devices: %d\n", e->device_count);
    }

    if (!e->bmodel_parsed) {
        printf("TPU bmodel: not provided\n");
        return;
    }

    printf("TPU bmodel: %s\n", e->bmodel_path);
    printf("TPU bmodel memory: instruction=%llu variable_instruction=%llu "
           "neuron=%llu coeff=%llu io=%llu\n",
           (unsigned long long)e->bmodel_info.instruction_bytes,
           (unsigned long long)e->bmodel_info.variable_instruction_bytes,
           (unsigned long long)e->bmodel_info.neuron_bytes,
           (unsigned long long)e->bmodel_info.coeff_bytes,
           (unsigned long long)e->bmodel_info.io_bytes);

    if (!e->device) {
        printf("TPU nets: not loaded (no device)\n");
        return;
    }

    const int nets = ds4_tpu_bmodel_net_count(e->device);
    printf("TPU nets: %d\n", nets);
    for (int i = 0; i < nets; i++) {
        const char *name = ds4_tpu_bmodel_net_name(e->device, i);
        printf("  [%d] %s\n", i, name ? name : "(unnamed)");
    }
}

int ds4_tpu_session_create(ds4_tpu_session **out,
                           ds4_tpu_engine *e,
                           char *err, size_t errlen) {
    (void)e;
    if (out) *out = NULL;
    tpu_set_err(err, errlen, "TPU execution is not implemented yet");
    return 1;
}

void ds4_tpu_session_free(ds4_tpu_session *s) {
    (void)s;
}

void ds4_tpu_session_reset(ds4_tpu_session *s) {
    (void)s;
}

int ds4_tpu_session_sync(ds4_tpu_session *s, int pos,
                         float *logits, int logits_cap,
                         char *err, size_t errlen) {
    (void)s;
    (void)pos;
    (void)logits;
    (void)logits_cap;
    tpu_set_err(err, errlen, "TPU execution is not implemented yet");
    return 1;
}

int ds4_tpu_session_eval(ds4_tpu_session *s, int token,
                         float *logits, int logits_cap,
                         char *err, size_t errlen) {
    (void)s;
    (void)token;
    (void)logits;
    (void)logits_cap;
    tpu_set_err(err, errlen, "TPU execution is not implemented yet");
    return 1;
}

int ds4_tpu_session_copy_logits(const ds4_tpu_session *s,
                                float *out, int cap) {
    (void)s;
    (void)out;
    (void)cap;
    return 1;
}

int ds4_tpu_session_pos(const ds4_tpu_session *s) {
    (void)s;
    return 0;
}

uint64_t ds4_tpu_session_payload_bytes(const ds4_tpu_session *s) {
    (void)s;
    return 0;
}

int ds4_tpu_session_save_payload(ds4_tpu_session *s, FILE *fp,
                                 char *err, size_t errlen) {
    (void)s;
    (void)fp;
    tpu_set_err(err, errlen, "TPU has no serializable KV payload yet");
    return 1;
}

int ds4_tpu_session_load_payload(ds4_tpu_session *s, FILE *fp,
                                 uint64_t payload_bytes,
                                 char *err, size_t errlen) {
    (void)s;
    (void)fp;
    (void)payload_bytes;
    tpu_set_err(err, errlen, "TPU has no serializable KV payload yet");
    return 1;
}
