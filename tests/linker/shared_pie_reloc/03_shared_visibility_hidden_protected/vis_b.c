int vis_b_internal_var = 29;

int vis_b_internal_fn(int x) {
    return x + 3;
}

__attribute__((visibility("default"))) int vis_b_exported_fn(int x) {
    return x * 4;
}
