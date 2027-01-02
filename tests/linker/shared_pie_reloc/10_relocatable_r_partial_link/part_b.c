extern int part_c_fn(int x);

static int helper(int x) {
    return x * 3;
}

int part_b_fn(int x) {
    return helper(x) + part_c_fn(x);
}
