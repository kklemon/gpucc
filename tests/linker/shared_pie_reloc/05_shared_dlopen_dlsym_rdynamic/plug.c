#include "plug.h"

extern int host_service_fn(int x);

struct PlugInfo plug_meta = { 42, "gpucc-plug", 7 };

int plug_alpha(int x) { return x + 10; }
int plug_beta(int x)  { return x * 2; }
int plug_gamma(int x) { return x - 3; }
int plug_delta(int x) { return host_service_fn(x) + plug_meta.version; }
