extern int host_plugin_hook(int x);

__attribute__((visibility("default"))) int plug_run(int x) {
    return host_plugin_hook(x) + 19;
}
