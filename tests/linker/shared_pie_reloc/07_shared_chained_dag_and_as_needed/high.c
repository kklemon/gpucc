extern int low_compute(int x);

int high_compute(int x) {
    return low_compute(x) + 100;
}
