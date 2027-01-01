#include "eval_common.h"
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"

static const char *LUA_BENCH_CHUNK =
"local function mix64(h, v)\n"
"  h = (h ~ v) * 1099511628211\n"
"  return h ~ (h >> 33)\n"
"end\n"
"\n"
"-- 1. N-body FP64 orbital simulation\n"
"local function run_nbody(steps)\n"
"  local bodies = {\n"
"    {x=0.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0, m=39.47841760435743},\n"
"    {x=4.84143144, y=-1.16032004, z=-0.10362204, vx=0.60632639, vy=2.81198684, vz=-0.02521836, m=0.03769367},\n"
"    {x=8.34336671, y=4.12479856, z=-0.40352341, vx=-1.01077434, vy=1.82566237, vz=0.00841576, m=0.01128632},\n"
"    {x=12.8943695, y=-15.1111514, z=-0.22330757, vx=1.08279100, vy=0.86871301, vz=-0.01083263, m=0.00172372},\n"
"    {x=15.3796971, y=-25.9193146, z=0.17925877, vx=0.97909073, vy=0.59469899, vz=-0.03475595, m=0.00203368},\n"
"  }\n"
"  local dt = 0.01\n"
"  local nb = #bodies\n"
"  for _ = 1, steps do\n"
"    for i = 1, nb do\n"
"      local bi = bodies[i]\n"
"      for j = i + 1, nb do\n"
"        local bj = bodies[j]\n"
"        local dx = bi.x - bj.x\n"
"        local dy = bi.y - bj.y\n"
"        local dz = bi.z - bj.z\n"
"        local d2 = dx*dx + dy*dy + dz*dz\n"
"        local mag = dt / (d2 * math.sqrt(d2))\n"
"        local mi = bi.m * mag\n"
"        local mj = bj.m * mag\n"
"        bi.vx = bi.vx - dx * mj; bi.vy = bi.vy - dy * mj; bi.vz = bi.vz - dz * mj\n"
"        bj.vx = bj.vx + dx * mi; bj.vy = bj.vy + dy * mi; bj.vz = bj.vz + dz * mi\n"
"      end\n"
"    end\n"
"    for i = 1, nb do\n"
"      local b = bodies[i]\n"
"      b.x = b.x + dt * b.vx\n"
"      b.y = b.y + dt * b.vy\n"
"      b.z = b.z + dt * b.vz\n"
"    end\n"
"  end\n"
"  local e = 0.0\n"
"  for i = 1, nb do\n"
"    local b = bodies[i]\n"
"    e = e + 0.5 * b.m * (b.vx*b.vx + b.vy*b.vy + b.vz*b.vz)\n"
"    for j = i + 1, nb do\n"
"      local bj = bodies[j]\n"
"      local dx, dy, dz = b.x - bj.x, b.y - bj.y, b.z - bj.z\n"
"      e = e - (b.m * bj.m) / math.sqrt(dx*dx + dy*dy + dz*dz)\n"
"    end\n"
"  end\n"
"  return math.floor(e * 100000.0 + 0.5)\n"
"end\n"
"\n"
"-- 2. Binary-tree allocation & GC churn\n"
"local function make_tree(depth)\n"
"  if depth == 0 then return {0} end\n"
"  return {depth, make_tree(depth - 1), make_tree(depth - 1)}\n"
"end\n"
"local function check_tree(t)\n"
"  if t[2] == nil then return 1 end\n"
"  return 1 + check_tree(t[2]) + check_tree(t[3])\n"
"end\n"
"local function run_gc_trees(reps)\n"
"  local total = 0\n"
"  for i = 1, reps do\n"
"    local a = make_tree(10)\n"
"    local b = make_tree(9)\n"
"    total = total + check_tree(a) + check_tree(b)\n"
"  end\n"
"  return total\n"
"end\n"
"\n"
"-- 3. Hash-table indexing & frequency aggregation\n"
"local function run_hashtab(n)\n"
"  local freq = {}\n"
"  local s = 1234567\n"
"  for i = 1, n do\n"
"    s = (s * 1103515245 + 12345) & 0x7fffffff\n"
"    local k = 'k_' .. tostring(s & 255)\n"
"    freq[k] = (freq[k] or 0) + (i & 15) + 1\n"
"  end\n"
"  local sum = 0\n"
"  for i = 0, 255 do\n"
"    local v = freq['k_' .. tostring(i)]\n"
"    if v then sum = sum + v * (i + 1) end\n"
"  end\n"
"  return sum\n"
"end\n"
"\n"
"-- 4. Recursive quicksort on deterministic array\n"
"local function qsort(a, lo, hi)\n"
"  while lo < hi do\n"
"    local piv = a[(lo + hi) >> 1]\n"
"    local i, j = lo, hi\n"
"    while i <= j do\n"
"      while a[i] < piv do i = i + 1 end\n"
"      while a[j] > piv do j = j - 1 end\n"
"      if i <= j then\n"
"        a[i], a[j] = a[j], a[i]\n"
"        i = i + 1; j = j - 1\n"
"      end\n"
"    end\n"
"    if j - lo < hi - i then\n"
"      if lo < j then qsort(a, lo, j) end\n"
"      lo = i\n"
"    else\n"
"      if i < hi then qsort(a, i, hi) end\n"
"      hi = j\n"
"    end\n"
"  end\n"
"end\n"
"local function run_sort(n, seed)\n"
"  local a = {}\n"
"  local s = seed\n"
"  for i = 1, n do\n"
"    s = (s * 1664525 + 1013904223) & 0xffffffff\n"
"    a[i] = s\n"
"  end\n"
"  qsort(a, 1, n)\n"
"  local chk = 0\n"
"  for i = 1, n, 16 do chk = mix64(chk, a[i]) end\n"
"  return chk\n"
"end\n"
"\n"
"-- 5. String pattern scanning & gsub\n"
"local LOG_SAMPLE = string.rep('INFO req_4821 latency=142ms region=us-east status=200; WARN req_9912 latency=883ms region=eu-west status=503; ', 40)\n"
"local function run_strings(reps)\n"
"  local acc = 0\n"
"  for r = 1, reps do\n"
"    local sum_lat = 0\n"
"    for id, lat, st in string.gmatch(LOG_SAMPLE, 'req_(%d+) latency=(%d+)ms region=[a-z-]+ status=(%d+)') do\n"
"      sum_lat = sum_lat + tonumber(lat) + tonumber(st) + (tonumber(id) & 63)\n"
"    end\n"
"    local _, cnt = string.gsub(LOG_SAMPLE, 'status=(%d+)', 'code=%1')\n"
"    acc = mix64(acc, sum_lat + cnt * r)\n"
"  end\n"
"  return acc\n"
"end\n"
"\n"
"function run_bench(iters)\n"
"  local h = 1469598103934665603\n"
"  for it = 1, iters do\n"
"    h = mix64(h, run_nbody(2500))\n"
"    h = mix64(h, run_gc_trees(6))\n"
"    h = mix64(h, run_hashtab(4096))\n"
"    h = mix64(h, run_sort(2048, 1337 + it * 97))\n"
"    h = mix64(h, run_strings(6))\n"
"  end\n"
"  return h\n"
"end\n";

static int call_lua_bench(lua_State *L, int iters, uint64_t *out_digest) {
    lua_getglobal(L, "run_bench");
    lua_pushinteger(L, (lua_Integer)iters);
    if (lua_pcall(L, 1, 1, 0) != LUA_OK) {
        fprintf(stderr, "lua error: %s\n", lua_tostring(L, -1));
        lua_pop(L, 1);
        return -1;
    }
    lua_Integer res = lua_tointeger(L, -1);
    lua_pop(L, 1);
    *out_digest = (uint64_t)res;
    return 0;
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const int iters = eval_scale_iters(16, scale);

    lua_State *L = luaL_newstate();
    if (!L) return 2;
    luaL_openlibs(L);

    if (luaL_dostring(L, LUA_BENCH_CHUNK) != LUA_OK) {
        fprintf(stderr, "lua load error: %s\n", lua_tostring(L, -1));
        lua_close(L);
        return 3;
    }

    /* Warm-up (not timed) */
    uint64_t warm_digest = 0;
    if (call_lua_bench(L, 1, &warm_digest) != 0) {
        lua_close(L);
        return 4;
    }

    /* Steady-state timed execution */
    uint64_t digest = 0;
    uint64_t t0 = eval_now_ns();
    if (call_lua_bench(L, iters, &digest) != 0) {
        lua_close(L);
        return 5;
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    /* Approximate VM inner work units per iter (~0.25M logical ops/iter) */
    double total_mops = 0.25 * (double)iters;
    double mops_s = total_mops / (kernel_ms / 1000.0);

    eval_print_result("lua54_compute_gc", kernel_ms, mops_s, "Mops/s", digest);
    lua_close(L);
    return 0;
}
