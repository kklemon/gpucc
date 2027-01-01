#define _GNU_SOURCE
#include "daemon/protocol.h"
#include <fcntl.h>

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
    int      heap;
} Buf;

static int buf_reserve(Buf *b, size_t extra) {
    if (b->len + extra <= b->cap) return 1;
    size_t ncap = b->cap ? b->cap * 2 : 4096;
    while (ncap < b->len + extra) ncap *= 2;
    uint8_t *p = b->heap ? (uint8_t *)realloc(b->data, ncap) : (uint8_t *)malloc(ncap);
    if (!p) return 0;
    if (!b->heap && b->len > 0) memcpy(p, b->data, b->len);
    b->data = p;
    b->cap = ncap;
    b->heap = 1;
    return 1;
}

static int buf_u32(Buf *b, uint32_t v) {
    if (!buf_reserve(b, 4)) return 0;
    uint8_t *p = b->data + b->len;
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
    b->len += 4;
    return 1;
}

static int buf_str(Buf *b, const char *s, size_t n) {
    if (!buf_u32(b, (uint32_t)n)) return 0;
    if (n > 0) {
        if (!buf_reserve(b, n)) return 0;
        memcpy(b->data + b->len, s, n);
        b->len += n;
    }
    return 1;
}

typedef struct {
    int     fd;
    int64_t deadline_ms;
    uint8_t buf[16384];
    size_t  pos;
    size_t  len;
} RespReader;

static int resp_fill(RespReader *rr) {
    rr->pos = 0;
    rr->len = 0;
    for (;;) {
        if (rr->deadline_ms > 0) {
            int64_t rem = rr->deadline_ms - gpucc_now_ms();
            if (rem <= 0) return -1;
            struct pollfd pfd;
            pfd.fd = rr->fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int wait_ms = (rem > 2147483647LL) ? 2147483647 : (int)rem;
            int pr = poll(&pfd, 1, wait_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return 0;
            }
            if (pr == 0) return -1;
        }
        ssize_t r = read(rr->fd, rr->buf, sizeof(rr->buf));
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        rr->len = (size_t)r;
        return 1;
    }
}

static int resp_read_u32(RespReader *rr, uint32_t *out) {
    uint8_t t[4];
    size_t got = 0;
    while (got < 4) {
        if (rr->pos == rr->len) {
            int fr = resp_fill(rr);
            if (fr != 1) return fr;
        }
        size_t avail = rr->len - rr->pos;
        size_t take = (4 - got < avail) ? (4 - got) : avail;
        memcpy(t + got, rr->buf + rr->pos, take);
        rr->pos += take;
        got += take;
    }
    *out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) |
           ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return 1;
}

static int resp_relay_str(RespReader *rr, int dst_fd) {
    uint32_t len = 0;
    int r = resp_read_u32(rr, &len);
    if (r != 1) return r;
    if (len > (64u << 20)) return 0;
    uint32_t rem = len;
    while (rem > 0) {
        if (rr->pos == rr->len) {
            r = resp_fill(rr);
            if (r != 1) return r;
        }
        size_t avail = rr->len - rr->pos;
        size_t take = ((size_t)rem < avail) ? (size_t)rem : avail;
        if (!gpucc_write_all_fd(dst_fd, rr->buf + rr->pos, take)) return 0;
        rr->pos += take;
        rem -= (uint32_t)take;
    }
    return 1;
}

static int resolve_daemon_exe(char *out, size_t out_sz) {
    const char *env_bin = getenv("GPUCC_DAEMON_BIN");
    if (env_bin && env_bin[0]) {
        size_t n = strlen(env_bin);
        if (n >= out_sz) return 0;
        memcpy(out, env_bin, n + 1);
        return 1;
    }
    char self_path[4096];
    ssize_t el = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
    if (el <= 0) return 0;
    self_path[el] = '\0';
    char *slash = strrchr(self_path, '/');
    if (slash) {
        size_t dir_len = (size_t)(slash - self_path + 1);
        if (dir_len + 6 > out_sz) return 0;
        memcpy(out, self_path, dir_len);
        memcpy(out + dir_len, "gpucc", 6);
    } else {
        if (6 > out_sz) return 0;
        memcpy(out, "gpucc", 6);
    }
    return 1;
}

int main(int argc, char **argv) {
    int stop_cmd = 0;
    const char *sock_path = NULL;
    char default_sock[256];
    int timeout_ms = gpucc_default_timeout_ms();

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--daemon-stop") == 0) {
            stop_cmd = 1;
        } else if (strcmp(argv[i], "--daemon-sock") == 0 && i + 1 < argc) {
            sock_path = argv[++i];
        } else if (strcmp(argv[i], "--timeout-ms") == 0 && i + 1 < argc) {
            timeout_ms = gpucc_parse_timeout_ms(argv[++i]);
        } else if (strncmp(argv[i], "--timeout-ms=", 13) == 0) {
            timeout_ms = gpucc_parse_timeout_ms(argv[i] + 13);
        }
    }
    if (!sock_path) {
        gpucc_default_daemon_sock(default_sock, sizeof(default_sock));
        sock_path = default_sock;
    }

    /* Fast path: connect directly without readlink("/proc/self/exe") on warm daemon! */
    int fd = gpucc_connect_daemon_sock(sock_path);
    if (fd < 0 && !stop_cmd) {
        char exe_path[4096];
        const char *exe = resolve_daemon_exe(exe_path, sizeof(exe_path)) ? exe_path : NULL;
        fd = gpucc_connect_or_spawn_daemon(sock_path, exe);
    }
    if (fd < 0) {
        if (stop_cmd) {
            gpucc_unlink_daemon_lock(sock_path);
            _exit(0);
        }
        fprintf(stderr, "gpucc-client: cannot connect to daemon at %s\n", sock_path);
        _exit(1);
    }

    uint8_t stack_req[16384];
    Buf req = { stack_req, 0, sizeof(stack_req), 0 };
    if (!buf_u32(&req, GPUCC_DAEMON_MAGIC) || !buf_u32(&req, stop_cmd ? GPUCC_DCMD_STOP : GPUCC_DCMD_COMPILE)) {
        close(fd);
        _exit(1);
    }

    if (!stop_cmd) {
        char cwdbuf[4096];
        const char *cwd = getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        if (!buf_str(&req, cwd, strlen(cwd))) { close(fd); _exit(1); }

        const char *vals[GPUCC_DAEMON_ENV_KEY_COUNT];
        uint32_t nenv = 0;
        for (size_t i = 0; i < GPUCC_DAEMON_ENV_KEY_COUNT; i++) {
            vals[i] = getenv(GPUCC_DAEMON_ENV_KEYS[i]);
            if (vals[i]) nenv++;
        }
        if (!buf_u32(&req, nenv)) { close(fd); _exit(1); }
        for (size_t i = 0; i < GPUCC_DAEMON_ENV_KEY_COUNT; i++) {
            if (vals[i]) {
                if (!buf_str(&req, GPUCC_DAEMON_ENV_KEYS[i], strlen(GPUCC_DAEMON_ENV_KEYS[i])) ||
                    !buf_str(&req, vals[i], strlen(vals[i]))) {
                    close(fd);
                    _exit(1);
                }
            }
        }

        if (!buf_u32(&req, (uint32_t)argc)) { close(fd); _exit(1); }
        for (int i = 0; i < argc; i++) {
            if (!buf_str(&req, argv[i], strlen(argv[i]))) { close(fd); _exit(1); }
        }
    }

    /* Fast-path single non-blocking send for small requests; fallback to poll+write on partial/EAGAIN */
    int wr = 1;
    size_t sent = 0;
    {
        ssize_t s = send(fd, req.data, req.len, MSG_DONTWAIT);
        if (s > 0) sent = (size_t)s;
        else if (s < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) wr = 0;
    }
    int64_t deadline_ms = (timeout_ms > 0) ? (gpucc_now_ms() + (int64_t)timeout_ms) : 0;
    if (wr == 1 && sent < req.len) {
        wr = gpucc_write_all_fd_timeout(fd, req.data + sent, req.len - sent, deadline_ms);
    }
    if (req.heap) free(req.data);
    if (wr != 1) {
        close(fd);
        if (wr < 0) {
            gpucc_kill_wedged_daemon(sock_path, timeout_ms);
            _exit(124);
        }
        _exit(1);
    }

    RespReader rr;
    rr.fd = fd;
    rr.deadline_ms = deadline_ms;
    rr.pos = 0;
    rr.len = 0;
    uint32_t rc_u = 1;
    int r1 = resp_read_u32(&rr, &rc_u);
    int r2 = (r1 == 1) ? resp_relay_str(&rr, STDOUT_FILENO) : r1;
    int r3 = (r2 == 1) ? resp_relay_str(&rr, STDERR_FILENO) : r2;
    if (r3 != 1) {
        close(fd);
        if (r3 < 0) {
            gpucc_kill_wedged_daemon(sock_path, timeout_ms);
            _exit(124);
        }
        _exit(1);
    }
    close(fd);
    _exit((int)(int32_t)rc_u);
}
