#include "eval_common.h"
#include "sqlite3.h"

static int exec_sql(sqlite3 *db, const char *sql) {
    char *err = NULL;
    int rc = sqlite3_exec(db, sql, NULL, NULL, &err);
    if (rc != SQLITE_OK) {
        if (err) {
            fprintf(stderr, "sqlite_olap error: %s\n", err);
            sqlite3_free(err);
        }
        return -1;
    }
    return 0;
}

static int run_olap_pass(
    sqlite3_stmt *q1,
    sqlite3_stmt *q2,
    sqlite3_stmt *q3,
    sqlite3_stmt *q4,
    int iter,
    uint64_t *digest
) {
    uint64_t h = *digest;

    /* Q1: 3-way JOIN + GROUP BY + HAVING + ORDER BY */
    sqlite3_reset(q1);
    sqlite3_bind_int(q1, 1, 10000 + (iter & 7) * 500);
    while (sqlite3_step(q1) == SQLITE_ROW) {
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q1, 0));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q1, 1));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q1, 2));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q1, 3));
    }

    /* Q2: Top-20 customers with correlated subquery filter */
    sqlite3_reset(q2);
    sqlite3_bind_int(q2, 1, (iter % 4));
    while (sqlite3_step(q2) == SQLITE_ROW) {
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q2, 0));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q2, 1));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q2, 2));
    }

    /* Q3: Window function moving SUM() OVER (PARTITION BY region ORDER BY order_day) */
    sqlite3_reset(q3);
    sqlite3_bind_int(q3, 1, 10 + (iter & 15));
    while (sqlite3_step(q3) == SQLITE_ROW) {
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q3, 0));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q3, 1));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q3, 2));
    }

    /* Q4: Multi-bucket CASE WHEN conditional aggregation */
    sqlite3_reset(q4);
    sqlite3_bind_int(q4, 1, 1 + (iter % 5));
    while (sqlite3_step(q4) == SQLITE_ROW) {
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q4, 0));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q4, 1));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q4, 2));
        h = eval_digest_u64(h, (uint64_t)sqlite3_column_int64(q4, 3));
    }

    *digest = h;
    return 0;
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const int iters = eval_scale_iters(8, scale);

    sqlite3 *db = NULL;
    if (sqlite3_open(":memory:", &db) != SQLITE_OK) return 2;

    if (exec_sql(db,
        "PRAGMA synchronous=OFF;"
        "PRAGMA journal_mode=MEMORY;"
        "PRAGMA temp_store=MEMORY;"
        "CREATE TABLE customers(cid INTEGER PRIMARY KEY, region INTEGER, tier INTEGER);"
        "CREATE TABLE orders(oid INTEGER PRIMARY KEY, cid INTEGER, order_day INTEGER, status INTEGER);"
        "CREATE TABLE lineitems(lid INTEGER PRIMARY KEY, oid INTEGER, qty INTEGER, unit_price INTEGER, disc INTEGER);"
    ) != 0) return 3;

    /* Populate dataset BEFORE timing: 1,000 customers, 5,000 orders, 15,000 lineitems */
    sqlite3_stmt *ins_c = NULL, *ins_o = NULL, *ins_l = NULL;
    if (sqlite3_prepare_v2(db, "INSERT INTO customers VALUES(?,?,?);", -1, &ins_c, NULL) != SQLITE_OK) return 4;
    if (sqlite3_prepare_v2(db, "INSERT INTO orders VALUES(?,?,?,?);", -1, &ins_o, NULL) != SQLITE_OK) return 5;
    if (sqlite3_prepare_v2(db, "INSERT INTO lineitems VALUES(?,?,?,?,?);", -1, &ins_l, NULL) != SQLITE_OK) return 6;

    uint64_t rng = 0x8877665544332211ULL;
    if (exec_sql(db, "BEGIN;") != 0) return 7;
    for (int c = 1; c <= 1000; c++) {
        uint64_t r = eval_xorshift64(&rng);
        sqlite3_reset(ins_c);
        sqlite3_bind_int(ins_c, 1, c);
        sqlite3_bind_int(ins_c, 2, (int)(r & 7u));
        sqlite3_bind_int(ins_c, 3, (int)((r >> 3) & 3u));
        if (sqlite3_step(ins_c) != SQLITE_DONE) return 8;
    }
    int lid = 1;
    for (int o = 1; o <= 5000; o++) {
        uint64_t r = eval_xorshift64(&rng);
        int cid = 1 + (int)(r % 1000u);
        int oday = 1 + (int)((r >> 10) % 365u);
        int status = (int)((r >> 20) & 3u);
        sqlite3_reset(ins_o);
        sqlite3_bind_int(ins_o, 1, o);
        sqlite3_bind_int(ins_o, 2, cid);
        sqlite3_bind_int(ins_o, 3, oday);
        sqlite3_bind_int(ins_o, 4, status);
        if (sqlite3_step(ins_o) != SQLITE_DONE) return 9;

        for (int k = 0; k < 3; k++) {
            uint64_t rl = eval_xorshift64(&rng);
            int qty = 1 + (int)(rl % 12u);
            int price = 100 + (int)((rl >> 4) % 4900u);
            int disc = (int)((rl >> 18) % 15u);
            sqlite3_reset(ins_l);
            sqlite3_bind_int(ins_l, 1, lid++);
            sqlite3_bind_int(ins_l, 2, o);
            sqlite3_bind_int(ins_l, 3, qty);
            sqlite3_bind_int(ins_l, 4, price);
            sqlite3_bind_int(ins_l, 5, disc);
            if (sqlite3_step(ins_l) != SQLITE_DONE) return 10;
        }
    }
    if (exec_sql(db, "COMMIT;") != 0) return 11;
    sqlite3_finalize(ins_c);
    sqlite3_finalize(ins_o);
    sqlite3_finalize(ins_l);

    if (exec_sql(db,
        "CREATE INDEX idx_ord_cid ON orders(cid);"
        "CREATE INDEX idx_ord_day ON orders(order_day);"
        "CREATE INDEX idx_li_oid ON lineitems(oid);"
        "ANALYZE;"
    ) != 0) return 12;

    sqlite3_stmt *q1 = NULL, *q2 = NULL, *q3 = NULL, *q4 = NULL;
    if (sqlite3_prepare_v2(db,
        "SELECT c.region, o.status, COUNT(*), SUM(l.qty * (l.unit_price - l.disc)) AS rev "
        "FROM customers c "
        "JOIN orders o ON o.cid = c.cid "
        "JOIN lineitems l ON l.oid = o.oid "
        "GROUP BY c.region, o.status "
        "HAVING rev > ? "
        "ORDER BY rev DESC, c.region ASC, o.status ASC;",
        -1, &q1, NULL) != SQLITE_OK) return 13;

    if (sqlite3_prepare_v2(db,
        "SELECT c.cid, COUNT(o.oid) AS n_ord, "
        "       (SELECT SUM(l.qty * l.unit_price) FROM lineitems l JOIN orders o2 ON o2.oid = l.oid WHERE o2.cid = c.cid) AS tot "
        "FROM customers c "
        "JOIN orders o ON o.cid = c.cid "
        "WHERE c.tier = ? "
        "GROUP BY c.cid "
        "ORDER BY tot DESC, c.cid ASC "
        "LIMIT 20;",
        -1, &q2, NULL) != SQLITE_OK) return 14;

    if (sqlite3_prepare_v2(db,
        "SELECT region, order_day, "
        "       SUM(day_rev) OVER (PARTITION BY region ORDER BY order_day ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) "
        "FROM ("
        "  SELECT c.region AS region, o.order_day AS order_day, SUM(l.qty * l.unit_price) AS day_rev "
        "  FROM customers c "
        "  JOIN orders o ON o.cid = c.cid "
        "  JOIN lineitems l ON l.oid = o.oid "
        "  WHERE o.order_day >= ? "
        "  GROUP BY c.region, o.order_day"
        ") "
        "ORDER BY region ASC, order_day ASC;",
        -1, &q3, NULL) != SQLITE_OK) return 15;

    if (sqlite3_prepare_v2(db,
        "SELECT c.tier, "
        "       SUM(CASE WHEN l.qty >= 8 THEN l.qty * l.unit_price ELSE 0 END), "
        "       SUM(CASE WHEN l.qty < 8 THEN l.qty * l.unit_price ELSE 0 END), "
        "       COUNT(*) "
        "FROM lineitems l "
        "JOIN orders o ON o.oid = l.oid "
        "JOIN customers c ON c.cid = o.cid "
        "WHERE l.disc >= ? "
        "GROUP BY c.tier "
        "ORDER BY c.tier ASC;",
        -1, &q4, NULL) != SQLITE_OK) return 16;

    /* Warm-up pass */
    uint64_t warm_digest = EVAL_FNV_OFFSET;
    if (run_olap_pass(q1, q2, q3, q4, 0, &warm_digest) != 0) return 17;

    /* Steady-state timed OLAP workload */
    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        if (run_olap_pass(q1, q2, q3, q4, it, &digest) != 0) return 18;
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    /* ~60,000 logical joined rows scanned per OLAP pass -> Mrows/s (Mops/s) */
    double total_mops = (0.06 * (double)iters);
    double mops_s = total_mops / (kernel_ms / 1000.0);

    eval_print_result("sqlite_olap_join_agg", kernel_ms, mops_s, "Mops/s", digest);

    sqlite3_finalize(q1);
    sqlite3_finalize(q2);
    sqlite3_finalize(q3);
    sqlite3_finalize(q4);
    sqlite3_close(db);
    return 0;
}
