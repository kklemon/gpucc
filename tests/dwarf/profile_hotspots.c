#define _GNU_SOURCE
#include <link.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#include <ucontext.h>

#define MAX_SAMPLES 8192

static uint64_t g_samples[MAX_SAMPLES];
static volatile sig_atomic_t g_sample_count = 0;
static volatile sig_atomic_t g_prof_enabled = 0;
static volatile uint64_t g_sink = 0;

static void sigprof_handler(int sig, siginfo_t *si, void *uctx) {
    (void)sig;
    (void)si;
    if (!g_prof_enabled || !uctx) {
        return;
    }
    const ucontext_t *uc = (const ucontext_t *)uctx;
    uint64_t rip = (uint64_t)uc->uc_mcontext.gregs[REG_RIP];
    sig_atomic_t idx = g_sample_count;
    if (idx < MAX_SAMPLES) {
        g_samples[idx] = rip;
        g_sample_count = idx + 1;
    }
}

static int find_bias_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    if (info->dlpi_name && info->dlpi_name[0] == '\0') {
        *(uint64_t *)data = (uint64_t)info->dlpi_addr;
        return 1;
    }
    return 0;
}

static uint64_t get_load_bias(void) {
    uint64_t bias = 0;
    dl_iterate_phdr(find_bias_cb, &bias);
    return bias;
}

static uint64_t cpu_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

__attribute__((noinline))
uint64_t hotspot_alpha(uint64_t seed, uint64_t iters) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL; /* LINE_MARK: ALPHA_LOOP_START */
    for (uint64_t i = 0; i < iters; i++) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        x ^= (x >> 17);
        x += (i ^ (x >> 29));
    }
    return x; /* LINE_MARK: ALPHA_LOOP_END */
}

__attribute__((noinline))
uint64_t hotspot_beta(uint64_t seed, uint64_t iters) {
    uint64_t y = seed ^ 0xbf58476d1ce4e5b9ULL; /* LINE_MARK: BETA_LOOP_START */
    for (uint64_t i = 0; i < iters; i++) {
        y = y * 2862933555777941757ULL + 3037000493ULL;
        y ^= (y >> 21);
        y += (i ^ (y >> 13));
    }
    return y; /* LINE_MARK: BETA_LOOP_END */
}

static void run_for_cpu_ms(int which, uint64_t target_ms) {
    uint64_t start = cpu_now_ns();
    uint64_t target_ns = target_ms * 1000000ULL;
    uint64_t acc = g_sink + 1ULL;
    while (cpu_now_ns() - start < target_ns) {
        if (which == 0) {
            acc = hotspot_alpha(acc, 400000ULL);
        } else {
            acc = hotspot_beta(acc, 400000ULL);
        }
    }
    g_sink ^= acc;
}

int main(int argc, char **argv) {
    int self_prof = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--no-self-prof") == 0) {
            self_prof = 0;
        }
    }

    if (self_prof) {
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_sigaction = sigprof_handler;
        sa.sa_flags = SA_SIGINFO | SA_RESTART;
        sigemptyset(&sa.sa_mask);
        if (sigaction(SIGPROF, &sa, NULL) != 0) {
            perror("sigaction");
            return 2;
        }

        g_prof_enabled = 1;
        struct itimerval itv;
        itv.it_interval.tv_sec = 0;
        itv.it_interval.tv_usec = 500; /* 2,000 Hz */
        itv.it_value.tv_sec = 0;
        itv.it_value.tv_usec = 500;
        if (setitimer(ITIMER_PROF, &itv, NULL) != 0) {
            perror("setitimer");
            return 3;
        }
    }

    /* ~70% CPU time in hotspot_alpha, ~30% CPU time in hotspot_beta (~200ms total) */
    run_for_cpu_ms(0, 140ULL);
    run_for_cpu_ms(1, 60ULL);

    if (self_prof) {
        struct itimerval disarm;
        memset(&disarm, 0, sizeof(disarm));
        setitimer(ITIMER_PROF, &disarm, NULL);
        g_prof_enabled = 0;
    }

    uint64_t bias = get_load_bias();
    int n = (int)g_sample_count;
    printf("LOAD_BIAS 0x%lx\n", (unsigned long)bias);
    printf("SAMPLES %d\n", n);
    for (int i = 0; i < n; i++) {
        uint64_t rip = g_samples[i];
        if (rip >= bias) {
            printf("RIP 0x%lx\n", (unsigned long)(rip - bias));
        }
    }
    printf("SINK 0x%lx\n", (unsigned long)g_sink);
    return 0;
}
