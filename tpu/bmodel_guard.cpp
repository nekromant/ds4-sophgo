/* C++ exception boundary for libbmrt.
 *
 * `bmrt_get_bmodel_info` throws std::runtime_error for missing, empty,
 * garbage, or truncated files.  The C ABI does not catch it, so the process
 * would abort.  This is the only C++ translation unit in the TPU backend; it
 * exists solely to turn that exception into a normal C error.
 */

#include "bmodel.h"

#include "bmdef.h"
#include "bmruntime_interface.h"

#include <cstdio>
#include <cstring>
#include <exception>

static void guard_set_err(char *err, size_t errlen, const char *msg) {
    if (err && errlen) std::snprintf(err, errlen, "%s", msg ? msg : "");
}

extern "C" int ds4_tpu_bmodel_parse_guarded(const char *path,
                                           ds4_tpu_bmodel_info *info,
                                           char *err, size_t errlen) {
    if (!info) {
        guard_set_err(err, errlen, "missing bmodel info output");
        return 1;
    }
    std::memset(info, 0, sizeof(*info));

    mem_info_t mem;
    std::memset(&mem, 0, sizeof(mem));
    try {
        if (!bmrt_get_bmodel_info(path, &mem)) {
            guard_set_err(err, errlen, "libbmrt rejected the bmodel");
            return 1;
        }
    } catch (const std::exception &ex) {
        guard_set_err(err, errlen, ex.what());
        return 1;
    } catch (...) {
        guard_set_err(err, errlen, "unknown libbmrt exception");
        return 1;
    }

    info->instruction_bytes = mem.instruction_mem.size;
    info->variable_instruction_bytes = mem.variable_instruction_mem.size;
    info->neuron_bytes = mem.neuron_mem.size;
    info->coeff_bytes = mem.coeff_mem.size;
    info->io_bytes = mem.io_mem.size;
    return 0;
}
