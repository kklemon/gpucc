#include "eval_common.h"
#include "yyjson.h"

static size_t build_json_corpus(char *buf, size_t cap, int num_orders) {
    static const char *const cities[] = {
        "San Francisco", "New York", "London", "Tokyo",
        "Berlin", "Toronto", "Sydney", "Singapore"
    };
    static const char *const statuses[] = {
        "shipped", "processing", "delivered", "cancelled"
    };
    static const char *const skus[] = {
        "GPU-A100", "CPU-EPYC", "NVME-4TB", "RAM-128G",
        "NIC-100G", "PSU-1600", "FAN-PWM", "CABLE-QSFP"
    };

    uint64_t rng = 0x20260101deadbeefULL;
    size_t pos = 0;
    pos += (size_t)snprintf(buf + pos, cap - pos, "{\"version\":2,\"batch\":\"eval_corpus\",\"orders\":[");

    for (int i = 0; i < num_orders; i++) {
        uint64_t r0 = eval_xorshift64(&rng);
        uint64_t r1 = eval_xorshift64(&rng);
        int n_items = 2 + (int)(r0 % 4);
        pos += (size_t)snprintf(buf + pos, cap - pos,
            "%s{\"id\":%d,\"customer\":{\"name\":\"User_%d\",\"city\":\"%s\",\"tier\":%d,\"vip\":%s},"
            "\"status\":\"%s\",\"priority\":%d,\"note\":\"Order \\\"#%d\\\" verified\\tok\",\"items\":[",
            (i == 0 ? "" : ","),
            100000 + i,
            (int)(r0 % 5000),
            cities[r0 & 7u],
            (int)((r0 >> 3) & 3u),
            ((r0 >> 5) & 1u) ? "true" : "false",
            statuses[r1 & 3u],
            (int)((r1 >> 2) % 10),
            i
        );
        for (int j = 0; j < n_items; j++) {
            uint64_t r2 = eval_xorshift64(&rng);
            int qty = 1 + (int)(r2 % 7);
            int cents = 1250 + (int)((r2 >> 4) % 98000);
            pos += (size_t)snprintf(buf + pos, cap - pos,
                "%s{\"sku\":\"%s\",\"qty\":%d,\"price\":%d.%02d,\"tags\":[\"hw\",\"v%d\"]}",
                (j == 0 ? "" : ","),
                skus[(r2 >> 8) & 7u],
                qty,
                cents / 100,
                cents % 100,
                (int)(r2 & 7u)
            );
        }
        pos += (size_t)snprintf(buf + pos, cap - pos, "],\"coupon\":%s}",
            ((r1 >> 8) & 3u) == 0 ? "null" : "\"SAVE10\"");
    }
    pos += (size_t)snprintf(buf + pos, cap - pos, "]}");
    return pos;
}

static uint64_t traverse_dom(yyjson_val *root) {
    uint64_t acc = EVAL_FNV_OFFSET;
    yyjson_val *orders = yyjson_obj_get(root, "orders");
    if (!orders || !yyjson_is_arr(orders)) return 0;

    size_t idx, max;
    yyjson_val *ord;
    yyjson_arr_foreach(orders, idx, max, ord) {
        yyjson_val *id = yyjson_obj_get(ord, "id");
        yyjson_val *prio = yyjson_obj_get(ord, "priority");
        yyjson_val *cust = yyjson_obj_get(ord, "customer");
        yyjson_val *items = yyjson_obj_get(ord, "items");
        acc = eval_digest_u64(acc, (uint64_t)yyjson_get_int(id));
        acc = eval_digest_u64(acc, (uint64_t)yyjson_get_int(prio));
        if (cust) {
            yyjson_val *city = yyjson_obj_get(cust, "city");
            const char *cs = yyjson_get_str(city);
            if (cs) acc = eval_digest_bytes(acc, (const uint8_t *)cs, yyjson_get_len(city));
            acc = eval_digest_u64(acc, yyjson_get_bool(yyjson_obj_get(cust, "vip")) ? 1u : 0u);
        }
        if (items) {
            size_t j, jmax;
            yyjson_val *it;
            yyjson_arr_foreach(items, j, jmax, it) {
                int64_t qty = yyjson_get_int(yyjson_obj_get(it, "qty"));
                double price = yyjson_get_num(yyjson_obj_get(it, "price"));
                int64_t cents = (int64_t)(price * 100.0 + 0.5);
                acc = eval_digest_u64(acc, (uint64_t)(qty * cents));
            }
        }
    }
    return acc;
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const size_t json_cap = 1024u * 1024u;
    const size_t pool_size = 4u * 1024u * 1024u;
    const int iters = eval_scale_iters(80, scale);

    char *json_buf = (char *)malloc(json_cap);
    void *pool_mem = malloc(pool_size);
    if (!json_buf || !pool_mem) return 2;

    size_t json_len = build_json_corpus(json_buf, json_cap, 900);
    if (json_len < 100000 || json_len >= json_cap - 1024) return 3;

    yyjson_alc alc;
    if (!yyjson_alc_pool_init(&alc, pool_mem, pool_size)) return 4;

    /* Warm-up */
    yyjson_doc *wdoc = yyjson_read_opts(json_buf, json_len, 0, &alc, NULL);
    if (!wdoc) return 5;
    uint64_t wsum = traverse_dom(yyjson_doc_get_root(wdoc));
    size_t wout_len = 0;
    char *wout = yyjson_write_opts(wdoc, 0, &alc, &wout_len, NULL);
    if (!wout || wout_len < 100000) return 6;
    alc.free(alc.ctx, wout);
    yyjson_doc_free(wdoc);
    if (wsum == 0) return 7;

    uint64_t digest = EVAL_FNV_OFFSET;
    size_t total_out_bytes = 0;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        yyjson_doc *doc = yyjson_read_opts(json_buf, json_len, 0, &alc, NULL);
        if (!doc) return 8;
        uint64_t dsum = traverse_dom(yyjson_doc_get_root(doc));
        size_t out_len = 0;
        char *out_str = yyjson_write_opts(doc, 0, &alc, &out_len, NULL);
        if (!out_str || out_len == 0) return 9;

        digest = eval_digest_u64(digest, dsum);
        digest = eval_digest_u64(digest, (uint64_t)out_len);
        digest = eval_digest_bytes(digest, (const uint8_t *)out_str + ((size_t)(it * 73) % (out_len - 128)), 128);
        total_out_bytes += out_len;

        alc.free(alc.ctx, out_str);
        yyjson_doc_free(doc);
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    double total_mb = (double)((uint64_t)json_len * (uint64_t)iters + (uint64_t)total_out_bytes) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("json_dom_parse_serialize", kernel_ms, mb_s, "MB/s", digest);
    free(pool_mem);
    free(json_buf);
    return 0;
}
