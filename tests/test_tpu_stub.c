/* Standalone unit test for the TPU stub module.
 *
 * Runs without ds4 internals, a device, libbmrt, or model weights.  Exercises
 * sync/eval logits, the first-token off-by-one contract, EOS fallback,
 * determinism and the closed failure modes.
 */

#include "tpu/engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void check(int cond, const char *what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        failures++;
    }
}

static void expect_one_hot(const float *logits, int n_vocab, int token,
                           const char *what) {
    int bad = 0;
    for (int i = 0; i < n_vocab; i++) {
        const float want = i == token ? 1000.0f : 0.0f;
        if (logits[i] != want) bad++;
    }
    if (bad) {
        fprintf(stderr, "FAIL: %s (%d logits off, token=%d)\n", what, bad, token);
        failures++;
    }
}

int main(void) {
    const int n_vocab = 32;
    const int eos = 2;
    const int script[] = {5, 6, 7};
    char err[256];

    ds4_tpu_engine *e = NULL;
    ds4_tpu_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.n_vocab = n_vocab;
    opt.n_layers = 4;
    opt.n_embd = 64;
    opt.ctx_size = 128;
    opt.prefill_chunk = 16;
    opt.eos_id = eos;
    opt.model_id = 77;
    opt.stub = true;

    err[0] = '\0';
    check(ds4_tpu_engine_open(&e, &opt, err, sizeof(err)) == 0, err);
    check(e != NULL, "engine handle");
    check(ds4_tpu_engine_vocab_size(e) == n_vocab, "vocab size");
    check(ds4_tpu_engine_eos(e) == eos, "eos id");
    check(ds4_tpu_engine_model_id(e) == 77, "model id");
    check(ds4_tpu_engine_is_stub(e), "stub flag");

    ds4_tpu_session *s = NULL;
    check(ds4_tpu_session_create(&s, e, err, sizeof(err)) == 0, err);
    check(s != NULL, "session handle");
    check(ds4_tpu_session_pos(s) == 0, "initial pos");

    check(ds4_tpu_session_set_script(s, script, 3, err, sizeof(err)) == 0, err);

    float *logits = malloc((size_t)n_vocab * sizeof(float));
    float *copy = malloc((size_t)n_vocab * sizeof(float));
    check(logits && copy, "logits buffers");

    /* 5.2: the first completion token comes from sync, not a dummy pre-token. */
    check(ds4_tpu_session_sync(s, 10, logits, n_vocab, err, sizeof(err)) == 0, err);
    expect_one_hot(logits, n_vocab, 5, "sync first token");
    check(ds4_tpu_session_pos(s) == 10, "pos after sync");

    /* Decode advances by one script token per eval. */
    check(ds4_tpu_session_eval(s, 5, logits, n_vocab, err, sizeof(err)) == 0, err);
    expect_one_hot(logits, n_vocab, 6, "eval second token");
    check(ds4_tpu_session_pos(s) == 11, "pos after first eval");

    check(ds4_tpu_session_copy_logits(s, copy, n_vocab) == 0, "copy logits");
    check(memcmp(logits, copy, (size_t)n_vocab * sizeof(float)) == 0,
          "copied logits match");

    check(ds4_tpu_session_eval(s, 6, logits, n_vocab, err, sizeof(err)) == 0, err);
    expect_one_hot(logits, n_vocab, 7, "eval third token");

    check(ds4_tpu_session_eval(s, 7, logits, n_vocab, err, sizeof(err)) == 0, err);
    expect_one_hot(logits, n_vocab, eos, "EOS after script");
    check(ds4_tpu_session_pos(s) == 13, "pos after script");

    check(ds4_tpu_session_payload_bytes(s) == 0, "stub payload is zero");
    check(ds4_tpu_session_save_payload(s, NULL, err, sizeof(err)) != 0,
          "save payload fails closed");

    /* 5.3: repeat requests are deterministic. */
    ds4_tpu_session *s2 = NULL;
    check(ds4_tpu_session_create(&s2, e, err, sizeof(err)) == 0, err);
    check(ds4_tpu_session_set_script(s2, script, 3, err, sizeof(err)) == 0, err);
    float *logits2 = malloc((size_t)n_vocab * sizeof(float));
    check(logits2 != NULL, "second logits buffer");
    check(ds4_tpu_session_sync(s2, 10, logits2, n_vocab, err, sizeof(err)) == 0, err);
    expect_one_hot(logits2, n_vocab, 5, "second session sync");

    ds4_tpu_session *s3 = NULL;
    check(ds4_tpu_session_create(&s3, e, err, sizeof(err)) == 0, err);
    check(ds4_tpu_session_set_script(s3, script, 3, err, sizeof(err)) == 0, err);
    float *logits3 = malloc((size_t)n_vocab * sizeof(float));
    check(logits3 != NULL, "third logits buffer");
    check(ds4_tpu_session_sync(s3, 10, logits3, n_vocab, err, sizeof(err)) == 0, err);
    check(memcmp(logits2, logits3, (size_t)n_vocab * sizeof(float)) == 0,
          "repeat session logits are identical");
    ds4_tpu_session_free(s3);
    free(logits3);

    ds4_tpu_session_reset(s2);
    check(ds4_tpu_session_pos(s2) == 0, "reset pos");
    check(ds4_tpu_session_eval(s2, 5, logits2, n_vocab, err, sizeof(err)) != 0,
          "eval before sync fails");

    ds4_tpu_session_free(s2);
    free(logits2);
    ds4_tpu_session_free(s);
    ds4_tpu_engine_close(e);

    /* Real bmodel execution is rejected until implemented. */
    memset(&opt, 0, sizeof(opt));
    opt.n_vocab = n_vocab;
    opt.eos_id = eos;
    opt.stub = true;
    opt.bmodel_path = "model.bmodel";
    check(ds4_tpu_engine_open(&e, &opt, err, sizeof(err)) != 0, "bmodel rejected");
    check(strstr(err, "not implemented") != NULL, "bmodel error text");

    /* Stub mode must be explicit. */
    memset(&opt, 0, sizeof(opt));
    opt.n_vocab = n_vocab;
    opt.eos_id = eos;
    check(ds4_tpu_engine_open(&e, &opt, err, sizeof(err)) != 0, "missing stub rejected");
    check(strstr(err, "--tpu-stub") != NULL, "stub error text");

    free(logits);
    free(copy);

    if (failures) {
        fprintf(stderr, "%d TPU stub test(s) failed\n", failures);
        return 1;
    }
    printf("test_tpu_stub: OK\n");
    return 0;
}
