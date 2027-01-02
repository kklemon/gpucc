#ifndef GPUCC_DAEMON_PROTOCOL_H
#define GPUCC_DAEMON_PROTOCOL_H

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define GPUCC_DAEMON_MAGIC 0x47505543u /* "GPUC" */
#define GPUCC_DCMD_COMPILE 1u
#define GPUCC_DCMD_STOP    2u

static const char *const GPUCC_DAEMON_ENV_KEYS[] = {
    "GPUCC_TRACE",
    "GPUCC_EXPERIMENTS",
    "GPUCC_NO_TU_CACHE",
    "GPUCC_NO_PCH",
    "GPUCC_MAX_PCHS",
    "GPUCC_NO_COMP_PCH",
    "GPUCC_KEEP_ASM",
    "GPUCC_NO_INPROC_ASM",
    "GPUCC_NO_TAIL_SCHED",
    "GPUCC_DISK_THREADS",
    "GPUCC_VERIFY",
    "GPUCC_ENABLE_LEAN",
    "GPUCC_NO_LEAN",
    "GPUCC_LEAN_LPW",
    "GPUCC_LEAN_WPS",
    "GPUCC_DUAL_LEAN",
    "GPUCC_DUAL_LEAN_TOKS",
    "GPUCC_NO_PAR_SPLIT",
    "GPUCC_NO_ICF",
    "GPUCC_FORCE_HOST_LD",
    "GPUCC_FORCE_GPU_USER_LD",
    "GPUCC_STRICT_GPU_LD",
    "GPUCC_NO_GPU_BZIMAGE",
    "GPUCC_NO_CACHE",
    "GPUCC_COLD_CACHE",
    "GPUCC_CACHE_DIR",
    "GPUCC_ENABLE_L2_CACHE",
    "GPUCC_MINIGAS_CACHE_DIR",
    "GPUCC_NO_MINIGAS_CACHE",
    "GPUCC_NO_KLINK_PARSE_CACHE",
    "GPUCC_NO_ELASTIC_BATCH",
    "GPUCC_NO_MICROBATCH",
    "GPUCC_MANIFEST_SHADOW",
    "GPUCC_MANIFEST_FORCE_UNCERTAIN",
    "GPUCC_FORCE_NO_REFLINK",
    "GPUCC_TRACE_STARTUP",
    "GPUCC_TRACE_SYNC",
    "GPUCC_NO_O3_FAST",
};

#define GPUCC_DAEMON_ENV_KEY_COUNT \
    (sizeof(GPUCC_DAEMON_ENV_KEYS) / sizeof(GPUCC_DAEMON_ENV_KEYS[0]))

static inline void gpucc_default_daemon_sock(char *buf, size_t buf_sz) {
    const char *env_s = getenv("GPUCC_DAEMON_SOCK");
    if (env_s && env_s[0]) {
        snprintf(buf, buf_sz, "%s", env_s);
    } else {
        snprintf(buf, buf_sz, "/tmp/gpucc_daemon_%u.sock", (unsigned)getuid());
    }
}

static inline int gpucc_write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        done += (size_t)w;
    }
    return 1;
}

static inline int gpucc_read_all_fd(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = read(fd, p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        done += (size_t)r;
    }
    return 1;
}

static inline int gpucc_read_u32_fd(int fd, uint32_t *out) {
    uint8_t t[4];
    if (!gpucc_read_all_fd(fd, t, 4)) return 0;
    *out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) |
           ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return 1;
}

static inline int gpucc_connect_daemon_sock(const char *sock_path) {
    size_t slen = strlen(sock_path);
    struct sockaddr_un addr;
    if (slen >= sizeof(addr.sun_path)) return -1;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, slen + 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static inline void gpucc_unlink_daemon_lock(const char *sock_path) {
    char lock_path[512];
    snprintf(lock_path, sizeof(lock_path), "%s.lock", sock_path);
    unlink(lock_path);
}

static inline int gpucc_connect_or_spawn_daemon(const char *sock_path, const char *daemon_exe) {
    /* Fast path: connect directly without touching any lock file */
    int fd = gpucc_connect_daemon_sock(sock_path);
    if (fd >= 0) return fd;
    if (!daemon_exe || !daemon_exe[0]) return -1;

    /* Slow path: serialize daemon auto-spawn via flock(<sock_path>.lock) */
    char lock_path[512];
    snprintf(lock_path, sizeof(lock_path), "%s.lock", sock_path);
    int lock_fd = open(lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (lock_fd < 0) return -1;
    while (flock(lock_fd, LOCK_EX) != 0) {
        if (errno == EINTR) continue;
        close(lock_fd);
        return -1;
    }

    /* Re-check inside the lock in case a sibling process already spawned the daemon */
    fd = gpucc_connect_daemon_sock(sock_path);
    if (fd >= 0) {
        flock(lock_fd, LOCK_UN);
        close(lock_fd);
        return fd;
    }

    pid_t pid = fork();
    if (pid == 0) {
        close(lock_fd);
        setsid();
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            if (devnull > 2) close(devnull);
        }
        unsetenv("GPUCC_DAEMON");
        char *dargv[] = { (char *)daemon_exe, (char *)"--daemon", (char *)"--daemon-sock", (char *)sock_path, NULL };
        execv(daemon_exe, dargv);
        _exit(127);
    }
    if (pid > 0) {
        const char *exp_env = getenv("GPUCC_EXPERIMENTS");
        int fast_poll = (exp_env && strstr(exp_env, "startup") != NULL && strcmp(exp_env, "none") != 0);
        if (fast_poll) {
            /* Fast exponential backoff (~200us -> 500us -> 1ms -> 5ms) eliminates 5ms sleep step on spawn */
            int total_us = 0;
            int tries = 0;
            while (total_us < 10000000) {
                int slp = (tries < 25) ? 200 : ((tries < 65) ? 500 : ((tries < 165) ? 1000 : 5000));
                usleep((useconds_t)slp);
                total_us += slp;
                tries++;
                fd = gpucc_connect_daemon_sock(sock_path);
                if (fd >= 0) break;
                int status = 0;
                if (waitpid(pid, &status, WNOHANG) == pid) break;
            }
        } else {
            for (int tries = 0; tries < 2000; tries++) {
                usleep(5000);
                fd = gpucc_connect_daemon_sock(sock_path);
                if (fd >= 0) break;
                int status = 0;
                if (waitpid(pid, &status, WNOHANG) == pid) break;
            }
        }
    }

    flock(lock_fd, LOCK_UN);
    close(lock_fd);
    return fd;
}

static inline int64_t gpucc_now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);
}

static inline int gpucc_parse_timeout_ms(const char *s) {
    if (!s || !s[0]) return 30000;
    char *endp = NULL;
    long v = strtol(s, &endp, 10);
    if (endp == s) return 30000;
    if (v <= 0) return 0;
    if (v > 2147483647L) return 2147483647;
    return (int)v;
}

static inline int gpucc_default_timeout_ms(void) {
    const char *env_t = getenv("GPUCC_TIMEOUT_MS");
    if (env_t && env_t[0]) return gpucc_parse_timeout_ms(env_t);
    return 30000;
}

/* Returns: 1 = ok, 0 = I/O error/EOF, -1 = timeout */
static inline int gpucc_write_all_fd_timeout(int fd, const void *buf, size_t n, int64_t deadline_ms) {
    if (deadline_ms <= 0) return gpucc_write_all_fd(fd, buf, n);
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        int64_t rem = deadline_ms - gpucc_now_ms();
        if (rem <= 0) return -1;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int wait_ms = (rem > 2147483647LL) ? 2147483647 : (int)rem;
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (pr == 0) return -1;
        ssize_t w = write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        done += (size_t)w;
    }
    return 1;
}

/* Returns: 1 = ok, 0 = I/O error/EOF, -1 = timeout */
static inline int gpucc_read_all_fd_timeout(int fd, void *buf, size_t n, int64_t deadline_ms) {
    if (deadline_ms <= 0) return gpucc_read_all_fd(fd, buf, n);
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        int64_t rem = deadline_ms - gpucc_now_ms();
        if (rem <= 0) return -1;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int wait_ms = (rem > 2147483647LL) ? 2147483647 : (int)rem;
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (pr == 0) return -1;
        ssize_t r = read(fd, p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        done += (size_t)r;
    }
    return 1;
}

static inline int gpucc_read_u32_fd_timeout(int fd, uint32_t *out, int64_t deadline_ms) {
    uint8_t t[4];
    int r = gpucc_read_all_fd_timeout(fd, t, 4, deadline_ms);
    if (r != 1) return r;
    *out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) |
           ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return 1;
}

static inline void gpucc_kill_wedged_daemon(const char *sock_path, int timeout_ms) {
    char pid_path[512];
    snprintf(pid_path, sizeof(pid_path), "%s.pid", sock_path);
    int pfd = open(pid_path, O_RDONLY);
    if (pfd >= 0) {
        char pbuf[64];
        ssize_t n = read(pfd, pbuf, sizeof(pbuf) - 1);
        close(pfd);
        if (n > 0) {
            pbuf[n] = '\0';
            long pid = strtol(pbuf, NULL, 10);
            if (pid > 1) {
                kill((pid_t)pid, SIGKILL);
                usleep(20000);
            }
        }
    }
    unlink(sock_path);
    unlink(pid_path);
    fprintf(stderr, "[GPUCC_TIMEOUT] Compilation timed out after %d ms; killed wedged daemon (sock=%s)\n",
            timeout_ms, sock_path);
    fflush(stderr);
}

#endif /* GPUCC_DAEMON_PROTOCOL_H */
