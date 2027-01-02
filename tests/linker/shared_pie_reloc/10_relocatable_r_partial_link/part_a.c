int common_shared;

static int helper(int x) {
    return x + 10;
}

int part_a_fn(int x) {
    common_shared += 3;
    return helper(x) + common_shared;
}
