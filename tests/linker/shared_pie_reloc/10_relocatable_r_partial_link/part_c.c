int common_shared;
int g_c_val = 7;

int part_c_fn(int x) {
    return x + g_c_val + common_shared;
}
