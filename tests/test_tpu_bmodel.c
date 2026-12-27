/* Direct test for the internal Sophgo runtime layer.
 *
 * Exercises the C ABI without ds4 internals, a device, or a full model.  The
 * bmodel paths are opt-in so CI can run the version/device probes on any host:
 *
 *   DS4_TPU_TEST_BMODEL=/path/to/valid.bmodel
 *   DS4_TPU_TEST_TRUNCATED_BMODEL=/path/to/truncated.bmodel
 */

#include "tpu/bmodel.h"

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

static const char *env_path(const char *name) {
    const char *path = getenv(name);
    return (path && path[0]) ? path : NULL;
}

int main(void) {
    char err[512] = "";

    const char *version = ds4_tpu_bmodel_version();
    check(version && version[0], "libbmrt version string");
    printf("libbmrt version: %s\n", version ? version : "(null)");

    int devices = -1;
    check(ds4_tpu_bmodel_device_count(&devices, err, sizeof(err)) == 0,
          "device count query");
    check(devices >= 0, "device count is non-negative");
    printf("device count: %d\n", devices);

    const char *valid = env_path("DS4_TPU_TEST_BMODEL");
    if (valid) {
        ds4_tpu_bmodel_info info;
        memset(&info, 0, sizeof(info));
        err[0] = '\0';
        check(ds4_tpu_bmodel_parse(valid, &info, err, sizeof(err)) == 0,
              err[0] ? err : "valid bmodel parse");
        check(info.instruction_bytes || info.variable_instruction_bytes ||
              info.neuron_bytes || info.coeff_bytes || info.io_bytes,
              "valid bmodel has memory sizes");
        printf("valid bmodel memory: instruction=%llu variable_instruction=%llu "
               "neuron=%llu coeff=%llu io=%llu\n",
               (unsigned long long)info.instruction_bytes,
               (unsigned long long)info.variable_instruction_bytes,
               (unsigned long long)info.neuron_bytes,
               (unsigned long long)info.coeff_bytes,
               (unsigned long long)info.io_bytes);
        if (devices == 0) {
            ds4_tpu_bmodel_device *dev = NULL;
            err[0] = '\0';
            check(ds4_tpu_bmodel_load(&dev, valid, 0, err, sizeof(err)) != 0,
                  "device open fails cleanly without a device");
            check(dev == NULL, "failed device open returns no handle");
            check(strstr(err, "cannot open Sophgo device") != NULL,
                  "missing-device error names the device");
            printf("no-device load error: %s\n", err);
        }
    } else {
        printf("SKIP: set DS4_TPU_TEST_BMODEL to parse a valid bmodel\n");
    }

    ds4_tpu_bmodel_info missing_info;
    err[0] = '\0';
    check(ds4_tpu_bmodel_parse("/nonexistent/ds4-tpu-test.bmodel",
                               &missing_info, err, sizeof(err)) != 0,
          "missing bmodel is rejected");
    check(strstr(err, "invalid bmodel") != NULL ||
          strstr(err, "cannot open bmodel") != NULL,
          "missing bmodel error is actionable");

    const char *truncated = env_path("DS4_TPU_TEST_TRUNCATED_BMODEL");
    if (truncated) {
        ds4_tpu_bmodel_info truncated_info;
        err[0] = '\0';
        check(ds4_tpu_bmodel_parse(truncated, &truncated_info,
                                   err, sizeof(err)) != 0,
              "truncated bmodel is rejected cleanly");
        check(strstr(err, "invalid bmodel") != NULL,
              "truncated bmodel error identifies the artifact");
        printf("truncated bmodel error: %s\n", err);
    } else {
        printf("SKIP: set DS4_TPU_TEST_TRUNCATED_BMODEL to reject a truncated bmodel\n");
    }

    if (failures) {
        fprintf(stderr, "%d TPU bmodel test(s) failed\n", failures);
        return 1;
    }
    printf("test_tpu_bmodel: OK\n");
    return 0;
}
