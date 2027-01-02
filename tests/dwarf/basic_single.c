#include <stdio.h>
#include <stdint.h>

struct Item {
    int id;
    long weight;
    double score;
};

static int g_counter = 17;

__attribute__((noinline))
static int classify(int code) {
    switch (code) {
        case 0: return 11;
        case 1: return 23;
        case 2: return 37;
        case 3: return 53;
        case 4: return 71;
        case 5: return 97;
        default: return code * 3 + 1;
    }
}

__attribute__((noinline))
long sum_items(const struct Item *items, int n) {
    long total = 0;
    double bonus = 0.0;
    for (int i = 0; i < n; i++) {
        int cls = classify(items[i].id & 7);
        total += items[i].weight + (long)cls;
        bonus += items[i].score * 1.25;
    }
    return total + (long)bonus + g_counter;
}

__attribute__((noinline))
void vec_scale_add(float *dst, const float *a, const float *b, float alpha, int n) {
    for (int i = 0; i < n; i++) {
        dst[i] = a[i] * alpha + b[i];
    }
}

int main(void) {
    struct Item items[6];
    for (int i = 0; i < 6; i++) {
        items[i].id = i;
        items[i].weight = (long)(i + 1) * 10;
        items[i].score = (double)(i + 1) * 2.0;
    }

    float a[16], b[16], dst[16];
    for (int i = 0; i < 16; i++) {
        a[i] = (float)i * 0.5f;
        b[i] = (float)(16 - i);
        dst[i] = 0.0f;
    }
    vec_scale_add(dst, a, b, 2.0f, 16);

    long s = sum_items(items, 6);
    long fsum = 0;
    for (int i = 0; i < 16; i++) {
        fsum += (long)dst[i];
    }
    if (s <= 0 || fsum <= 0) {
        fprintf(stderr, "unexpected sum: s=%ld fsum=%ld\n", s, fsum);
        return 1;
    }
    return 0;
}
