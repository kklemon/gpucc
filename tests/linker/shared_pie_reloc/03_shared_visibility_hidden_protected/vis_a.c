extern __attribute__((visibility("hidden"))) int vis_b_internal_fn(int x);
extern __attribute__((visibility("hidden"))) int vis_b_internal_var;
extern __attribute__((visibility("default"))) int vis_b_exported_fn(int x);

__attribute__((visibility("hidden"))) int vis_hidden_var = 11;

__attribute__((visibility("hidden"))) int vis_hidden_fn(int x) {
    return x + vis_hidden_var;
}

__attribute__((visibility("protected"))) int vis_protected_fn(int x) {
    return x * 2 + 1;
}

__attribute__((visibility("default"))) int vis_default_fn(int x) {
    return vis_hidden_fn(x) + vis_protected_fn(x) +
           vis_b_internal_fn(x) + vis_b_internal_var + vis_b_exported_fn(x);
}
