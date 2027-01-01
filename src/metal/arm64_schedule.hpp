#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace gpucc {
// Per-workload daemon feedback. Times describe the current host and GPU
// together, including synchronization. No compiler output is cached here.
struct ArmSchedule {
    enum Mode { mixed, front, cpu, wide, modes };
    static const char* name(Mode m) {
        switch (m) {
            case mixed: return "mixed";
            case front: return "front";
            case cpu: return "cpu";
            case wide: return "wide";
            default: return "fixed";
        }
    }
    struct Score {
        double ms[3]{};
        size_t samples = 0;
        void add(double value) { ms[samples++%3] = value; }
        double median() const {
            if (samples < 3) return samples == 2 ? (ms[0]+ms[1])*0.5 : ms[0];
            double a = ms[0], b = ms[1], c = ms[2];
            return std::max(std::min(a,b),std::min(std::max(a,b),c));
        }
    } score[modes];
    size_t rounds = 0, tokens = 0, definitions = 0, longest = 0;
    size_t candidates = 3;

    Mode select() const {
        // Run real requests only. Rotate three times to tolerate a
        // pipeline creation stall, then periodically refresh one rival.
        if (rounds < 3*candidates) return Mode(rounds%candidates);
        if (rounds%16 == 15) return Mode((rounds/16)%candidates);
        Mode best = mixed;
        for (size_t i = 1; i < candidates; ++i)
            if (score[i].median() < score[best].median()) best = Mode(i);
        return best;
    }

    static bool changed(size_t old, size_t now) {
        return now > old+old/3 || now+now/3 < old;
    }

    void observe(Mode mode, double ms, size_t body_tokens, size_t count,
                 size_t maximum, size_t workers) {
        if (rounds && (changed(tokens,body_tokens) || changed(definitions,count) || changed(longest,maximum))) {
            *this = ArmSchedule{};
            if (mode != mixed) return;
        }
        if (!rounds) {
            tokens = body_tokens;
            definitions = count;
            longest = maximum;
            // Broader GPU coverage is worth testing when host concurrency
            // is constrained and there are enough nontrivial jobs to fill
            // multiple SIMD groups. Keep very long outliers on the CPU.
            if (workers <= 16 && definitions >= 64 && longest > 96 &&
                tokens >= 32*definitions) candidates = 4;
        }
        score[mode].add(ms);
        ++rounds;
    }
};
} // namespace gpucc
