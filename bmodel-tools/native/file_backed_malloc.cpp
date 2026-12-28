// File-backed allocator shim for `model_tool --combine`.
//
// The upstream `ModelGen` keeps the whole output binary in a `std::vector`.
// Its constructor takes a `uint32_t` reserve size, so a ~20 GiB output cannot be
// preallocated (the value wraps at 4 GiB) and geometric vector growth needs
// old+new buffers resident.  This shim backs large allocations with an
// unlinked, sparse file under FILE_BACKED_MALLOC_DIR so the kernel can evict
// pages instead of OOM-killing the process.  Small allocations use glibc
// directly.
//
// Build: g++ -O2 -std=c++17 -fPIC -shared -pthread file_backed_malloc.cpp \
//          -o libfile_backed_malloc.so
// Use:   LD_PRELOAD=./libfile_backed_malloc.so \
//        FILE_BACKED_MALLOC_DIR=/path/to/tmp \
//        FILE_BACKED_MALLOC_THRESHOLD=$((32*1024*1024)) model_tool --combine ...
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <malloc.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>

extern "C" {
void *__libc_malloc(size_t);
void __libc_free(void *);
void *__libc_calloc(size_t, size_t);
void *__libc_realloc(void *, size_t);
void *__libc_memalign(size_t, size_t);
}

namespace {

constexpr size_t kMaxEntries = 4096;
constexpr size_t kDefaultThreshold = 32ull * 1024 * 1024;
constexpr size_t kPage = 4096;

struct Entry {
  void *ptr = nullptr;
  size_t size = 0;
  size_t map_length = 0;
};

Entry g_entries[kMaxEntries];
size_t g_count = 0;
pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

size_t threshold() {
  static size_t value = [] {
    const char *raw = getenv("FILE_BACKED_MALLOC_THRESHOLD");
    if (raw == nullptr || *raw == '\0') {
      return kDefaultThreshold;
    }
    char *end = nullptr;
    unsigned long long parsed = strtoull(raw, &end, 10);
    if (end == raw || parsed == 0) {
      return kDefaultThreshold;
    }
    return static_cast<size_t>(parsed);
  }();
  return value;
}

const char *temporary_directory() {
  const char *value = getenv("FILE_BACKED_MALLOC_DIR");
  return (value != nullptr && *value != '\0') ? value : "/tmp";
}

bool make_file_backed(size_t size, void **out, size_t *map_length) {
  size_t length = ((size + kPage - 1) / kPage) * kPage + kPage;
  char template_path[4096];
  int written = snprintf(template_path, sizeof(template_path), "%s/file-backed-XXXXXX",
                         temporary_directory());
  if (written <= 0 || static_cast<size_t>(written) >= sizeof(template_path)) {
    return false;
  }
  int fd = mkstemp(template_path);
  if (fd < 0) {
    return false;
  }
  if (ftruncate(fd, static_cast<off_t>(length)) != 0) {
    close(fd);
    unlink(template_path);
    return false;
  }
  void *base = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  unlink(template_path);
  close(fd);
  if (base == MAP_FAILED) {
    return false;
  }
  *out = static_cast<char *>(base) + kPage;
  *map_length = length;
  return true;
}

Entry *find_entry(void *ptr) {
  for (size_t index = 0; index < g_count; ++index) {
    if (g_entries[index].ptr == ptr) {
      return &g_entries[index];
    }
  }
  return nullptr;
}

void *allocate(size_t size) {
  if (size < threshold()) {
    return __libc_malloc(size);
  }
  void *ptr = nullptr;
  size_t map_length = 0;
  if (!make_file_backed(size, &ptr, &map_length)) {
    return __libc_malloc(size);
  }
  pthread_mutex_lock(&g_lock);
  bool tracked = g_count < kMaxEntries;
  if (tracked) {
    g_entries[g_count++] = Entry{ptr, size, map_length};
  }
  pthread_mutex_unlock(&g_lock);
  if (!tracked) {
    munmap(static_cast<char *>(ptr) - kPage, map_length);
    return __libc_malloc(size);
  }
  return ptr;
}

}  // namespace

extern "C" void *malloc(size_t size) { return allocate(size); }

extern "C" void free(void *ptr) {
  if (ptr == nullptr) {
    return;
  }
  pthread_mutex_lock(&g_lock);
  Entry *entry = find_entry(ptr);
  if (entry == nullptr) {
    pthread_mutex_unlock(&g_lock);
    __libc_free(ptr);
    return;
  }
  void *base = static_cast<char *>(entry->ptr) - kPage;
  size_t length = entry->map_length;
  *entry = g_entries[--g_count];
  pthread_mutex_unlock(&g_lock);
  munmap(base, length);
}

extern "C" void *calloc(size_t count, size_t size) {
  size_t total = 0;
  if (__builtin_mul_overflow(count, size, &total)) {
    return nullptr;
  }
  if (total < threshold()) {
    return __libc_calloc(count, size);
  }
  return allocate(total);  // mmap of a sparse file is zero-filled
}

extern "C" void *realloc(void *ptr, size_t size) {
  if (ptr == nullptr) {
    return allocate(size);
  }
  if (size == 0) {
    free(ptr);
    return nullptr;
  }
  pthread_mutex_lock(&g_lock);
  Entry *entry = find_entry(ptr);
  if (entry == nullptr) {
    pthread_mutex_unlock(&g_lock);
    return __libc_realloc(ptr, size);
  }
  size_t old_size = entry->size;
  pthread_mutex_unlock(&g_lock);
  if (size <= old_size) {
    return ptr;
  }
  void *next = allocate(size);
  if (next == nullptr) {
    return nullptr;
  }
  memcpy(next, ptr, std::min(old_size, size));
  pthread_mutex_lock(&g_lock);
  entry = find_entry(ptr);
  if (entry != nullptr) {
    void *base = static_cast<char *>(entry->ptr) - kPage;
    size_t length = entry->map_length;
    *entry = g_entries[--g_count];
    pthread_mutex_unlock(&g_lock);
    munmap(base, length);
  } else {
    pthread_mutex_unlock(&g_lock);
  }
  return next;
}

extern "C" int posix_memalign(void **out, size_t alignment, size_t size) {
  if (out == nullptr) {
    return 22;  // EINVAL
  }
  if (alignment <= kPage && size >= threshold()) {
    void *ptr = allocate(size);
    *out = ptr;
    return ptr == nullptr ? 12 : 0;  // ENOMEM
  }
  void *ptr = __libc_memalign(alignment, size);
  *out = ptr;
  return ptr == nullptr ? 12 : 0;
}

extern "C" void *aligned_alloc(size_t alignment, size_t size) {
  if (alignment <= kPage && size >= threshold()) {
    return allocate(size);
  }
  return __libc_memalign(alignment, size);
}

extern "C" void *memalign(size_t alignment, size_t size) {
  if (alignment <= kPage && size >= threshold()) {
    return allocate(size);
  }
  return __libc_memalign(alignment, size);
}
