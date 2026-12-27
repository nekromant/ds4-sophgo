#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200112L
#endif

#include "bmodel.h"

#include "bmdef.h"
#include "bmlib_runtime.h"
#include "bmruntime_interface.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* Exported by libbmrt but not declared in the public headers. */
extern const char *libbmrt_version(void);

/* tpu/bmodel_guard.cpp: converts libbmrt's C++ exceptions into C errors. */
int ds4_tpu_bmodel_parse_guarded(const char *path, ds4_tpu_bmodel_info *info,
                                 char *err, size_t errlen);

struct ds4_tpu_bmodel_device {
    bm_handle_t handle;
    void *bmrt;
    int net_count;
};

static void bmodel_set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || errlen == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

const char *ds4_tpu_bmodel_version(void) {
    const char *version = libbmrt_version();
    return (version && version[0]) ? version : "libbmrt version unknown";
}

int ds4_tpu_bmodel_device_count(int *count, char *err, size_t errlen) {
    if (!count) {
        bmodel_set_err(err, errlen, "missing device-count output");
        return 1;
    }
    *count = 0;
    int devices = 0;
    const bm_status_t status = bm_dev_getcount(&devices);
    /* A missing driver reports BM_ERR_FAILURE rather than crashing.  Treat
     * any non-success as "no usable device" so callers can fail honestly. */
    if (status == BM_SUCCESS && devices > 0) *count = devices;
    return 0;
}

int ds4_tpu_bmodel_parse(const char *path, ds4_tpu_bmodel_info *info,
                         char *err, size_t errlen) {
    if (!info) {
        bmodel_set_err(err, errlen, "missing bmodel info output");
        return 1;
    }
    memset(info, 0, sizeof(*info));
    if (!path || !path[0]) {
        bmodel_set_err(err, errlen, "bmodel path is not set");
        return 1;
    }
    struct stat st;
    if (stat(path, &st) != 0) {
        bmodel_set_err(err, errlen, "cannot open bmodel %s: %s",
                       path, strerror(errno));
        return 1;
    }
    if (!S_ISREG(st.st_mode)) {
        bmodel_set_err(err, errlen, "bmodel %s is not a regular file", path);
        return 1;
    }
    if (st.st_size == 0) {
        bmodel_set_err(err, errlen, "bmodel %s is empty", path);
        return 1;
    }

    char guard_err[256] = "";
    if (ds4_tpu_bmodel_parse_guarded(path, info,
                                     guard_err, sizeof(guard_err)) != 0) {
        bmodel_set_err(err, errlen, "invalid bmodel %s: %s",
                       path,
                       guard_err[0] ? guard_err : "libbmrt rejected the artifact");
        return 1;
    }
    return 0;
}

int ds4_tpu_bmodel_load(ds4_tpu_bmodel_device **out, const char *path,
                        int index, char *err, size_t errlen) {
    if (!out) {
        bmodel_set_err(err, errlen, "missing bmodel device output");
        return 1;
    }
    *out = NULL;
    if (!path || !path[0]) {
        bmodel_set_err(err, errlen, "bmodel path is not set");
        return 1;
    }
    if (index < 0) {
        bmodel_set_err(err, errlen, "invalid Sophgo device index %d", index);
        return 1;
    }

    bm_handle_t handle = NULL;
    const bm_status_t status = bm_dev_request(&handle, index);
    if (status != BM_SUCCESS || !handle) {
        bmodel_set_err(err, errlen,
                       "cannot open Sophgo device %d (bm_dev_request status %d)",
                       index, (int)status);
        return 1;
    }

    void *bmrt = bmrt_create_ex(&handle, 1);
    if (!bmrt) {
        bm_dev_free(handle);
        bmodel_set_err(err, errlen,
                       "failed to create the bmrt runtime for device %d", index);
        return 1;
    }
    if (!bmrt_load_bmodel(bmrt, path)) {
        bmrt_destroy(bmrt);
        bm_dev_free(handle);
        bmodel_set_err(err, errlen,
                       "failed to load bmodel %s onto device %d", path, index);
        return 1;
    }

    int net_count = bmrt_get_network_number(bmrt);
    if (net_count < 0) net_count = 0;

    ds4_tpu_bmodel_device *dev = calloc(1, sizeof(*dev));
    if (!dev) {
        bmrt_destroy(bmrt);
        bm_dev_free(handle);
        bmodel_set_err(err, errlen, "out of memory opening the bmodel");
        return 1;
    }
    dev->handle = handle;
    dev->bmrt = bmrt;
    dev->net_count = net_count;
    *out = dev;
    return 0;
}

void ds4_tpu_bmodel_free(ds4_tpu_bmodel_device *dev) {
    if (!dev) return;
    if (dev->bmrt) bmrt_destroy(dev->bmrt);
    if (dev->handle) bm_dev_free(dev->handle);
    free(dev);
}

int ds4_tpu_bmodel_net_count(const ds4_tpu_bmodel_device *dev) {
    return dev ? dev->net_count : 0;
}

const char *ds4_tpu_bmodel_net_name(const ds4_tpu_bmodel_device *dev,
                                    int index) {
    if (!dev || !dev->bmrt || index < 0 || index >= dev->net_count) return NULL;
    return bmrt_get_network_name(dev->bmrt, index);
}
