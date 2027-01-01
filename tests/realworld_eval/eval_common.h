#ifndef GPUCC_REALWORLD_EVAL_COMMON_H
#define GPUCC_REALWORLD_EVAL_COMMON_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t eval_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double eval_parse_scale(int argc, char **argv, double default_scale) {
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
        char *endp = NULL;
        double v = strtod(argv[1], &endp);
        if (endp != argv[1] && v > 0.0 && v <= 100.0) {
            return v;
        }
    }
    return default_scale;
}

static inline int eval_scale_iters(int base_iters, double scale) {
    int n = (int)(base_iters * scale + 0.5);
    return n < 1 ? 1 : n;
}

/* Deterministic 64-bit FNV-1a + SplitMix64 digest helpers */
#define EVAL_FNV_OFFSET 14695981039346656037ULL
#define EVAL_FNV_PRIME  1099511628211ULL

static inline uint64_t eval_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t eval_digest_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= EVAL_FNV_PRIME;
    return h ^ (h >> 33);
}

static inline uint64_t eval_digest_bytes(uint64_t h, const uint8_t *data, size_t len) {
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w = 0;
        memcpy(&w, data + i, 8);
        h ^= w;
        h *= EVAL_FNV_PRIME;
    }
    for (; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= EVAL_FNV_PRIME;
    }
    return h;
}

static inline uint64_t eval_xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

/*
 * Generate a realistic, structured mixed corpus (JSON API objects + English prose
 * + structured log lines + binary telemetry records) for compression benchmarks.
 * Avoids trivial LCG byte patterns so LZ77 hash chains, BWT, and entropy coders
 * behave like real production data.
 */
static inline void eval_fill_structured_corpus(uint8_t *buf, size_t len) {
    static const char *const words[] = {
        "compiler", "pipeline", "register", "allocator", "schedule", "loop",
        "vector", "branch", "latency", "throughput", "memory", "cache",
        "protocol", "request", "response", "payload", "session", "metric",
        "database", "transaction", "index", "cursor", "storage", "journal",
        "packet", "checksum", "stream", "buffer", "encoder", "decoder",
        "service", "cluster"
    };
    static const char *const levels[] = { "INFO", "WARN", "DEBUG", "TRACE" };
    static const char *const regions[] = { "us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1" };

    uint64_t rng = 0x517cc1b727220a95ULL;
    size_t pos = 0;
    unsigned rec_id = 1000;

    while (pos < len) {
        char tmp[320];
        int n = 0;
        unsigned kind = (unsigned)(eval_xorshift64(&rng) & 3U);
        if (kind == 0) {
            /* JSON API record */
            unsigned w0 = (unsigned)(eval_xorshift64(&rng) & 31U);
            unsigned w1 = (unsigned)(eval_xorshift64(&rng) & 31U);
            unsigned rg = (unsigned)(eval_xorshift64(&rng) & 3U);
            unsigned ms = (unsigned)(eval_xorshift64(&rng) % 4500U);
            unsigned sz = (unsigned)(eval_xorshift64(&rng) % 65536U);
            n = snprintf(tmp, sizeof(tmp),
                "{\"id\":%u,\"region\":\"%s\",\"service\":\"%s_%s\",\"latency_us\":%u,\"bytes\":%u,\"ok\":%s}\n",
                rec_id, regions[rg], words[w0], words[w1], ms, sz, (rec_id & 7U) ? "true" : "false");
        } else if (kind == 1) {
            /* Structured server log line */
            unsigned lv = (unsigned)(eval_xorshift64(&rng) & 3U);
            unsigned w0 = (unsigned)(eval_xorshift64(&rng) & 31U);
            unsigned w1 = (unsigned)(eval_xorshift64(&rng) & 31U);
            unsigned w2 = (unsigned)(eval_xorshift64(&rng) & 31U);
            n = snprintf(tmp, sizeof(tmp),
                "2026-04-%02uT%02u:%02u:%02uZ [%s] %s/%s: processed %u items for %s (rc=0)\n",
                1U + (rec_id % 28U), (rec_id / 3600U) % 24U, (rec_id / 60U) % 60U, rec_id % 60U,
                levels[lv], words[w0], words[w1], (unsigned)(eval_xorshift64(&rng) % 999U), words[w2]);
        } else if (kind == 2) {
            /* English-like prose sentence */
            unsigned w0 = (unsigned)(eval_xorshift64(&rng) & 31U);
            unsigned w1 = (unsigned)(eval_xorshift64(&rng) & 31U);
            unsigned w2 = (unsigned)(eval_xorshift64(&rng) & 31U);
            unsigned w3 = (unsigned)(eval_xorshift64(&rng) & 31U);
            n = snprintf(tmp, sizeof(tmp),
                "The %s subsystem optimizes %s performance across %s nodes while minimizing %s overhead.\n",
                words[w0], words[w1], words[w2], words[w3]);
        } else {
            /* Binary telemetry struct (32 bytes with structured header + delta counters) */
            uint32_t hdr[8];
            hdr[0] = 0x54454C4DU; /* "TELM" */
            hdr[1] = rec_id;
            hdr[2] = (rec_id >> 2) * 16U;
            hdr[3] = (uint32_t)(eval_xorshift64(&rng) & 0x0FFFU);
            hdr[4] = (uint32_t)(eval_xorshift64(&rng) & 0xFFFFU);
            hdr[5] = hdr[2] + (hdr[3] & 0xFFU);
            hdr[6] = 0x00010203U ^ (rec_id & 0x1FU);
            hdr[7] = (uint32_t)eval_mix64((uint64_t)rec_id);
            memcpy(tmp, hdr, 32);
            n = 32;
        }
        if (n <= 0) break;
        size_t chunk = (size_t)n;
        if (pos + chunk > len) chunk = len - pos;
        memcpy(buf + pos, tmp, chunk);
        pos += chunk;
        rec_id++;
    }
}

static inline void eval_print_result(
    const char *name,
    double kernel_ms,
    double throughput,
    const char *unit,
    uint64_t digest
) {
    printf(
        "EVAL_RESULT name=%s kernel_ms=%.3f throughput=%.3f unit=%s digest=0x%016llx OK\n",
        name,
        kernel_ms,
        throughput,
        unit,
        (unsigned long long)digest
    );
}

#endif /* GPUCC_REALWORLD_EVAL_COMMON_H */
