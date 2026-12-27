#ifndef DS4_TPU_BMODEL_H
#define DS4_TPU_BMODEL_H

/* Internal Sophgo runtime layer.
 *
 * All libbmrt/libbmlib calls live behind this C ABI.  The engine, host, CLI,
 * and server layers include this header only: they never see bmrt types or
 * headers.  A future runtime (for example tpuv7) can replace bmodel.c without
 * changing the public ds4 engine/session contract.
 */

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t instruction_bytes;
    uint64_t variable_instruction_bytes;
    uint64_t neuron_bytes;
    uint64_t coeff_bytes;
    uint64_t io_bytes;
} ds4_tpu_bmodel_info;

typedef struct ds4_tpu_bmodel_device ds4_tpu_bmodel_device;

/* libbmrt's own version string.  Never NULL. */
const char *ds4_tpu_bmodel_version(void);

/* Count Sophgo devices.  A host with no driver or device is a clean zero, not
 * an error.  Returns 0 unless the arguments are invalid. */
int ds4_tpu_bmodel_device_count(int *count, char *err, size_t errlen);

/* Parse a bmodel header without a device.  Returns 0 on success; on failure
 * fills err with an actionable invalid-artifact message. */
int ds4_tpu_bmodel_parse(const char *path, ds4_tpu_bmodel_info *info,
                         char *err, size_t errlen);

/* Open device `index`, create the bmrt handle, load the bmodel, and enumerate
 * its nets.  Used only when a device exists; never runs inference. */
int ds4_tpu_bmodel_load(ds4_tpu_bmodel_device **out, const char *path,
                        int index, char *err, size_t errlen);
void ds4_tpu_bmodel_free(ds4_tpu_bmodel_device *dev);

int ds4_tpu_bmodel_net_count(const ds4_tpu_bmodel_device *dev);
const char *ds4_tpu_bmodel_net_name(const ds4_tpu_bmodel_device *dev,
                                    int index);

#endif /* DS4_TPU_BMODEL_H */
