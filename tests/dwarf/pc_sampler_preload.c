/*
 * pc_sampler_preload.c - Lightweight unprivileged LD_PRELOAD ITIMER_PROF
 * (SIGPROF + ucontext_t REG_RIP) statistical PC sampler for DWARF profiling tests.
 *
 * Build:
 *   gcc -O2 -shared -fPIC tests/dwarf/pc_sampler_preload.c -o libdwarf_pcsampler.so
 *
 * Usage:
 *   DWARF_PROF_OUT=/tmp/samples.txt LD_PRELOAD=./libdwarf_pcsampler.so ./target
 *
 * Emits one hex link-time address ("0x<rip - load_bias>") per sampled RIP
 * falling inside the main executable's executable PT_LOAD segment(s).
 */

#define _GNU_SOURCE
#include <elf.h>
#include <link.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <ucontext.h>

#define MAX_PRELOAD_SAMPLES 16384

static uint64_t g_rips[MAX_PRELOAD_SAMPLES];
static volatile sig_atomic_t g_rip_count = 0;
static volatile sig_atomic_t g_armed = 0;
static char g_out_path[1024];

struct main_exec_range {
    uint64_t load_bias;
    uint64_t lo;
    uint64_t hi;
    int found;
};

static int find_main_exec_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    struct main_exec_range *r = (struct main_exec_range *)data;
    if (info->dlpi_name && info->dlpi_name[0] == '\0') {
        r->load_bias = (uint64_t)info->dlpi_addr;
        r->lo = UINT64_MAX;
        r->hi = 0;
        for (ElfW(Half) i = 0; i < info->dlpi_phnum; i++) {
            const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
            if (ph->p_type == PT_LOAD && (ph->p_flags & PF_X)) {
                uint64_t seg_lo = r->load_bias + (uint64_t)ph->p_vaddr;
                uint64_t seg_hi = seg_lo + (uint64_t)ph->p_memsz;
                if (seg_lo < r->lo) r->lo = seg_lo;
                if (seg_hi > r->hi) r->hi = seg_hi;
                r->found = 1;
            }
        }
        return 1;
    }
    return 0;
}

static void preload_sigprof(int sig, siginfo_t *si, void *uctx) {
    (void)sig;
    (void)si;
    if (!g_armed || !uctx) {
        return;
    }
    const ucontext_t *uc = (const ucontext_t *)uctx;
    uint64_t rip = (uint64_t)uc->uc_mcontext.gregs[REG_RIP];
    sig_atomic_t idx = g_rip_count;
    if (idx < MAX_PRELOAD_SAMPLES) {
        g_rips[idx] = rip;
        g_rip_count = idx + 1;
    }
}

__attribute__((constructor))
static void pc_sampler_init(void) {
    const char *out = getenv("DWARF_PROF_OUT");
    if (!out || !out[0]) {
        return;
    }
    snprintf(g_out_path, sizeof(g_out_path), "%s", out);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = preload_sigprof;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGPROF, &sa, NULL) != 0) {
        return;
    }

    g_armed = 1;
    struct itimerval itv;
    itv.it_interval.tv_sec = 0;
    itv.it_interval.tv_usec = 500; /* 2,000 Hz */
    itv.it_value.tv_sec = 0;
    itv.it_value.tv_usec = 500;
    setitimer(ITIMER_PROF, &itv, NULL);
}

__attribute__((destructor))
static void pc_sampler_fini(void) {
    if (!g_armed) {
        return;
    }
    struct itimerval disarm;
    memset(&disarm, 0, sizeof(disarm));
    setitimer(ITIMER_PROF, &disarm, NULL);
    g_armed = 0;

    struct main_exec_range rng;
    memset(&rng, 0, sizeof(rng));
    dl_iterate_phdr(find_main_exec_cb, &rng);

    FILE *fp = fopen(g_out_path, "w");
    if (!fp) {
        return;
    }
    int n = (int)g_rip_count;
    for (int i = 0; i < n; i++) {
        uint64_t rip = g_rips[i];
        if (rng.found && rip >= rng.lo && rip < rng.hi) {
            fprintf(fp, "0x%lx\n", (unsigned long)(rip - rng.load_bias));
        }
    }
    fclose(fp);
}
