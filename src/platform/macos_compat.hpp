// src/platform/macos_compat.hpp - what the POSIX bodies of the platform layer name and Darwin has not, or spells
// otherwise. Included by those bodies alone, after their system headers.
#pragma once
#if defined(__APPLE__)

#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

// Darwin turns the page cache off per descriptor (F_NOCACHE, after the open), not with an open flag.
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef SOCK_CLOEXEC
#define SOCK_CLOEXEC 0
#endif
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
// No transparent huge pages: an advice value madvise() refuses with EINVAL, which the callers take as "not granted".
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE (-1)
#endif
#ifndef MADV_NOHUGEPAGE
#define MADV_NOHUGEPAGE (-1)
#endif

namespace basalt::platform::macos {

/// Reads and writes of `fd` bypass the page cache, and the kernel reads nothing ahead of them. False: they stay cached.
inline bool set_uncached(int fd) {
    if (fd < 0 || ::fcntl(fd, F_NOCACHE, 1) == -1) return false;
    (void) ::fcntl(fd, F_RDAHEAD, 0);
    return true;
}

/// pipe2(fds, O_CLOEXEC). A child another thread starts between the two calls can inherit the ends.
inline int pipe_cloexec(int fds[2]) {
    if (::pipe(fds) != 0) return -1;
    for (int i = 0; i < 2; ++i) (void) ::fcntl(fds[i], F_SETFD, FD_CLOEXEC);
    return 0;
}

/// The read-ahead hint posix_fadvise(POSIX_FADV_WILLNEED) gives.
inline void will_need(int fd, uint64_t off, uint64_t bytes) {
    struct radvisory r {};
    r.ra_offset = (off_t) off;
    r.ra_count = (int) (bytes < (1ull << 30) ? bytes : (1ull << 30));
    (void) ::fcntl(fd, F_RDADVISE, &r);
}

}  // namespace basalt::platform::macos

#endif  // defined(__APPLE__)
